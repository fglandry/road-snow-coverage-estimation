"""Precomputes a teacher HeatmapRegressor's heatmaps for every image of the
dataset, so a student can load them from disk instead of running the teacher
during training (for the teacher pattern correlation loss).

Heatmaps are saved as float16 (H, W) tensors in [0, score_max], one file per
image, at <teacher_path>/teacher_heatmaps/<split>/<image stem>.pt (see
teacher_heatmap_path), next to a config.json recording the teacher's logit
grid shape (see teacher_grid_shape).
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RoadSnowDataset, collate_batch
from models.heatmap_model import load_checkpoint as load_heatmap_checkpoint


def teacher_heatmap_path(teacher_path, split, image_path):
    """Where the teacher's heatmap for `image_path` (in `split`) is stored."""
    return Path(teacher_path) / "teacher_heatmaps" / split / f"{Path(image_path).stem}.pt"


def teacher_grid_shape(teacher_path):
    """(h, w) of the teacher's logit grid (its heatmaps are that grid
    upsampled), saved by precompute_teacher_heatmaps, or None if unknown."""
    config_path = Path(teacher_path) / "teacher_heatmaps" / "config.json"
    if not config_path.exists():
        return None
    return tuple(json.loads(config_path.read_text())["grid_shape"])


def load_teacher(teacher_path, device):
    """Loads the teacher HeatmapRegressor (frozen, eval mode) and its image processor."""
    teacher, image_processor = load_heatmap_checkpoint(Path(teacher_path), device)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher, image_processor


def _all_heatmaps_saved(teacher_path, dataset_dir, splits):
    if teacher_grid_shape(teacher_path) is None:
        return False
    for split in splits:
        for path in (Path(dataset_dir) / split).iterdir():
            if path.is_file() and path.suffix.lower() in (".jpeg", ".jpg", ".png") \
                    and not teacher_heatmap_path(teacher_path, split, path).exists():
                return False
    return True


@torch.no_grad()
def precompute_teacher_heatmaps(teacher_path, dataset_dir, device, splits=("train", "val", "test"),
                                batch_size=8, num_workers=4, mask_pixel_values_with_segmentation=False,
                                overwrite=False):
    """Runs the teacher over every image of `splits` (without augmentation)
    and saves its heatmaps. Images that already have a saved heatmap are
    skipped unless `overwrite`, so re-running only fills in what's missing.
    Also records the teacher's logit grid shape (see teacher_grid_shape).

    If every image already has a saved heatmap (and config.json exists), returns
    without loading the teacher, so precomputed maps from elsewhere (e.g. ExCEL's
    tools/snow_cam.py, a folder without model.pt) can be used as a teacher."""
    if not overwrite and _all_heatmaps_saved(teacher_path, dataset_dir, splits):
        print(f"All teacher heatmaps already saved under {teacher_path}; teacher not loaded")
        return
    teacher, image_processor = load_teacher(teacher_path, device)
    print(f"Loaded teacher from {teacher_path}")

    config_path = Path(teacher_path) / "teacher_heatmaps" / "config.json"
    if overwrite or not config_path.exists():
        # one image is enough: the grid only depends on the (fixed) input size
        dataset = RoadSnowDataset(Path(dataset_dir) / splits[0], image_processor, history_len=0,
                                  mask_pixel_values_with_segmentation=mask_pixel_values_with_segmentation)
        pixel_values, segmentation, _, _, _, labels, *_ = collate_batch([dataset[0]])
        # labels: needed by oracle_global_token teachers
        teacher(pixel_values=pixel_values.to(device), segmentation=segmentation.to(device), labels=labels.to(device))
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps({"grid_shape": list(teacher.grid_shape)}, indent=2))
    print(f"  teacher logit grid: {teacher_grid_shape(teacher_path)}")

    for split in splits:
        dataset = RoadSnowDataset(
            Path(dataset_dir) / split, image_processor, history_len=0,
            mask_pixel_values_with_segmentation=mask_pixel_values_with_segmentation,
        )
        if not overwrite:
            dataset.paths = [p for p in dataset.paths if not teacher_heatmap_path(teacher_path, split, p).exists()]
        if not dataset.paths:
            print(f"  {split}: all teacher heatmaps already saved")
            continue

        out_dir = teacher_heatmap_path(teacher_path, split, "x").parent
        out_dir.mkdir(parents=True, exist_ok=True)
        # shuffle=False: batch i holds dataset.paths[i * batch_size:(i + 1) * batch_size]
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_batch)
        start = 0
        for pixel_values, segmentation, _, _, _, labels, *_ in tqdm(loader, desc=f"teacher heatmaps ({split})", leave=False):
            _, _, heatmap = teacher(pixel_values=pixel_values.to(device), segmentation=segmentation.to(device),
                                    labels=labels.to(device))
            for path, sample_heatmap in zip(dataset.paths[start:start + len(heatmap)], heatmap):
                torch.save(sample_heatmap.half().cpu().clone(), teacher_heatmap_path(teacher_path, split, path))
            start += len(heatmap)
        print(f"  {split}: saved {start} teacher heatmaps to {out_dir}")

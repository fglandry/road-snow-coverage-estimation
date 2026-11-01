import argparse
import bisect
import multiprocessing
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFile
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm
from transformers import AutoImageProcessor

DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"
RAW_DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "dataset"
SEGMENTED_DIR = Path(__file__).resolve().parent / "dataset" / "segmented"

class RoadSnowDataset(Dataset):
    """Images labeled by a `<label>_` filename prefix, regressed as a float.

    Each sample also carries the `history_len` images captured by the same
    camera immediately before it (looked up in `history_dir` by filename
    timestamp), oldest first, for models that use temporal context.
    """

    def __init__(
        self,
        split_dir,
        image_processor,
        history_dir=RAW_DATASET_DIR,
        history_len=10,
        debug_dir=None,
        segmented_dir=SEGMENTED_DIR,
        mask_pixel_values_with_segmentation=False,
        track_loaded_filenames=False,
        augment=False,
        teacher_structural_heatmap_dir=None,
        global_token_dir=None,
        teacher_coarse_heatmap_dir=None,
        teacher_heatmap_dir=None,
    ):
        self.image_processor = image_processor
        # <teacher>/teacher_heatmaps/<split> (see utils/teacher_heatmaps.py): when
        # set, each sample also returns the teacher's precomputed (H, W) heatmap
        self.teacher_structural_heatmap_dir = Path(teacher_structural_heatmap_dir) if teacher_structural_heatmap_dir is not None else None
        # same, for a second (coarse) teacher (train.py's --teacher-coarse)
        self.teacher_coarse_heatmap_dir = Path(teacher_coarse_heatmap_dir) if teacher_coarse_heatmap_dir is not None else None
        # and for a third teacher, compared at the student's own grid (train.py's --teacher)
        self.teacher_heatmap_dir = Path(teacher_heatmap_dir) if teacher_heatmap_dir is not None else None
        # <global encoder>/global_tokens[_masked]/<split> (see utils/global_tokens.py):
        # when set, each sample also returns HeatmapRegressor's precomputed global token
        self.global_token_dir = Path(global_token_dir) if global_token_dir is not None else None
        self.history_dir = Path(history_dir)
        self.history_len = history_len
        self.segmented_dir = Path(segmented_dir)
        self.mask_pixel_values_with_segmentation = mask_pixel_values_with_segmentation
        self._camera_index = {}

        # applied to the raw RGB image (in _load_image, before image_processor's
        # resize/normalize), for both the current frame and every history frame --
        # never to segmentation/segmentation_history, which have their own loader
        
        """
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)
            ], p=0.5),
            transforms.RandomRotation(5),
        ]) if augment else None
        """

        # photometric only (per frame): the geometric part (flip, rotation) is
        # drawn once per sample in __getitem__ and applied identically to the
        # image, its segmentation mask, the history frames and the teacher
        # heatmap, so they stay aligned (see _geometric_augment)
        self.transform = transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1
            )
        ], p=0.5) if augment else None
        self.augment = augment
        if augment:
            print("Using data augmentation")

        self.debug_dir = Path(debug_dir) if debug_dir is not None else None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        if track_loaded_filenames:
            # a Manager dict (rather than a plain set) so filenames accumulate
            # correctly even when DataLoader workers load samples in subprocesses
            self.loaded_filenames = multiprocessing.Manager().dict()
        else:
            self.loaded_filenames = None

        self.paths = []
        for path in sorted(Path(split_dir).iterdir()):
            if not path.is_file():
                continue
            try:
                Image.open(path).convert("RGB").load()
            except Exception as e:
                print(f"  skipping unreadable image {path}: {e}")
                continue
            self.paths.append(path)

    def __len__(self):
        return len(self.paths)

    def _camera_frames(self, camera):
        """Sorted (timestamp, path) list of every raw frame for `camera`, built
        once per camera and cached (filenames only, no image decoding)."""
        if camera not in self._camera_index:
            entries = []
            camera_dir = self.history_dir / camera
            if camera_dir.is_dir():
                for path in camera_dir.iterdir():
                    if not path.is_file():
                        continue
                    try:
                        _, timestamp = parse_camera_and_timestamp(path.name)
                    except ValueError:
                        continue
                    entries.append((timestamp, path))
                entries.sort(key=lambda entry: entry[0])
            self._camera_index[camera] = entries
        return self._camera_index[camera]

    def _load_image(self, path):
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return self.image_processor(image, return_tensors="pt")["pixel_values"][0]

    def _load_segmentation(self, camera, timestamp, size):
        """Loads the binary road-snow mask for `camera`/`timestamp`, resized
        (nearest neighbor, to preserve the binary values) to `size` (H, W).
        Returns a zero mask if none exists for this frame."""
        seg_path = self.segmented_dir / camera / f"{camera}_{timestamp}.png"
        if not seg_path.is_file():
            raise Exception()
            return torch.zeros(size, dtype=torch.float32)
        mask = Image.open(seg_path).convert("L").resize((size[1], size[0]), Image.NEAREST)
        return torch.from_numpy(np.array(mask)).float() / 255.0

    @staticmethod
    def _geometric_augment(x, flip, angle, interpolation):
        """Horizontal flip (if `flip`) then rotation by `angle` degrees of a
        (C, H, W) or (H, W) tensor; areas rotated in from outside are filled
        with 0 (off-road for masks)."""
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        if flip:
            x = TF.hflip(x)
        if angle != 0:
            x = TF.rotate(x, angle, interpolation=interpolation, fill=0.0)
        return x.squeeze(0) if squeeze else x

    def _apply_segmentation_mask(self, pixel_values, segmentation):
        """Zeroes out the parts of `pixel_values` (C, H, W) outside the (H, W)
        segmentation mask."""
        return pixel_values * segmentation.unsqueeze(0)

    def _unnormalize(self, pixel_values):
        mean = torch.tensor(self.image_processor.image_mean).view(-1, 1, 1)
        std = torch.tensor(self.image_processor.image_std).view(-1, 1, 1)
        image = (pixel_values * std + mean).clamp(0, 1)
        return image.permute(1, 2, 0).numpy()

    def _save_debug_plot(self, path, history, current, label):
        frames = list(history) + [current]
        tags = [f"t-{len(history) - i}" for i in range(len(history))] + ["current"]

        fig, axes = plt.subplots(1, len(frames), figsize=(2 * len(frames), 2.5))
        for ax, frame, tag in zip(axes, frames, tags):
            ax.imshow(self._unnormalize(frame))
            ax.set_title(tag, fontsize=8)
            ax.axis("off")
        fig.suptitle(f"{path.stem}  label={label:.1f}")
        fig.tight_layout()

        out_path = self.debug_dir / f"{path.stem}.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"  debug: saved {out_path}")

    def save_loaded_filenames(self, out_dir, split_name):
        """Writes every image filename loaded so far (as a current or
        historical frame) to `out_dir/loaded_filenames_<split_name>.txt`, one
        per line, sorted. Meant to be called once a full epoch (or evaluation
        pass) has finished iterating over this dataset. `split_name` (e.g.
        "train", "val", "test") keeps different splits' files from colliding
        when they share the same `out_dir`."""
        if self.loaded_filenames is None:
            return
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"loaded_filenames_{split_name}.txt"
        out_path.write_text("\n".join(sorted(self.loaded_filenames.keys())) + "\n")
        print(f"  saved {len(self.loaded_filenames)} loaded filenames to {out_path}")

    def _history_images(self, camera, timestamp, step=3, load_segmentation=True):
        """Returns a chronological list of (timestamp, path, pixel_values,
        segmentation) for up to `history_len` frames, each `step` frames
        apart, before `timestamp`. Each frame carries its own segmentation
        mask (looked up by that frame's own camera/timestamp), since the
        road-snow mask can vary from frame to frame -- unless
        `load_segmentation` is False, in which case `segmentation` is always
        None (skips the mask lookup entirely, e.g. when only filenames are
        needed and segmentation masks may not exist yet)."""
        entries = self._camera_frames(camera)
        timestamps = [entry[0] for entry in entries]
        end = bisect.bisect_left(timestamps, timestamp)

        history = []
        i = end - step
        while i >= 0 and len(history) < self.history_len:
            frame_timestamp, frame_path = entries[i]
            try:
                frame_pixel_values = self._load_image(frame_path)
                frame_segmentation = (
                    self._load_segmentation(camera, frame_timestamp, frame_pixel_values.shape[-2:])
                    if load_segmentation else None
                )
                history.append((frame_timestamp, frame_path, frame_pixel_values, frame_segmentation))
            except Exception as e:
                print(f"  skipping unreadable history image {frame_path}: {e}")
            #step = step * 2
            i -= step
        history.reverse()
        return history

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = float(path.name.split("_", 1)[0])
        camera, timestamp = parse_camera_and_timestamp(path.name)

        pixel_values = self._load_image(path)
        segmentation = self._load_segmentation(camera, timestamp, pixel_values.shape[-2:])

        # --save-loaded-filenames only needs filenames, not the (potentially
        # missing, and expensive to load) per-frame history masks, unless
        # they're also needed to mask pixel_values
        needs_segmentation_history = self.mask_pixel_values_with_segmentation or self.loaded_filenames is None

        history = self._history_images(camera, timestamp, load_segmentation=needs_segmentation_history)
        if not history:
            history = [(timestamp, path, pixel_values, segmentation if needs_segmentation_history else None)]
        while len(history) < self.history_len:
            history.insert(0, history[0])

        history_timestamps = [t for t, _, _, _ in history]
        history_frames = [frame for _, _, frame, _ in history]
        history_segmentations = [seg for _, _, _, seg in history]

        teacher_structural_heatmap = None
        if self.teacher_structural_heatmap_dir is not None:
            teacher_structural_heatmap = torch.load(self.teacher_structural_heatmap_dir / f"{path.stem}.pt", weights_only=True).float()
        teacher_heatmap = None
        if self.teacher_heatmap_dir is not None:
            teacher_heatmap = torch.load(self.teacher_heatmap_dir / f"{path.stem}.pt", weights_only=True).float()
        teacher_coarse_heatmap = None
        if self.teacher_coarse_heatmap_dir is not None:
            teacher_coarse_heatmap = torch.load(self.teacher_coarse_heatmap_dir / f"{path.stem}.pt", weights_only=True).float()
        # a whole-image embedding: not geometrically augmented below
        global_token = None
        if self.global_token_dir is not None:
            global_token = torch.load(self.global_token_dir / f"{path.stem}.pt", weights_only=True)

        if self.augment:
            # same draw as the old per-image transform: flip with p=0.5, a
            # rotation in [-5, 5] degrees with p=0.5 -- but shared by every
            # spatial tensor of the sample
            flip = torch.rand(1).item() < 0.5
            angle = torch.empty(1).uniform_(-5, 5).item() if torch.rand(1).item() < 0.5 else 0.0
            if flip or angle != 0:
                bilinear, nearest = TF.InterpolationMode.BILINEAR, TF.InterpolationMode.NEAREST
                pixel_values = self._geometric_augment(pixel_values, flip, angle, bilinear)
                segmentation = self._geometric_augment(segmentation, flip, angle, nearest)
                history_frames = [self._geometric_augment(frame, flip, angle, bilinear) for frame in history_frames]
                history_segmentations = [
                    None if seg is None else self._geometric_augment(seg, flip, angle, nearest)
                    for seg in history_segmentations
                ]
                if teacher_structural_heatmap is not None:
                    teacher_structural_heatmap = self._geometric_augment(teacher_structural_heatmap, flip, angle, bilinear)
                if teacher_heatmap is not None:
                    teacher_heatmap = self._geometric_augment(teacher_heatmap, flip, angle, bilinear)
                if teacher_coarse_heatmap is not None:
                    teacher_coarse_heatmap = self._geometric_augment(teacher_coarse_heatmap, flip, angle, bilinear)

        if self.mask_pixel_values_with_segmentation:
            pixel_values = self._apply_segmentation_mask(pixel_values, segmentation)
            history_frames = [
                self._apply_segmentation_mask(frame, seg)
                for frame, seg in zip(history_frames, history_segmentations)
            ]

        if self.loaded_filenames is not None:
            self.loaded_filenames[path.name] = True
            for _, frame_path, _, _ in history:
                self.loaded_filenames[frame_path.name] = True

        #if self.debug_dir is not None:
        #    self._save_debug_plot(path, history_frames, pixel_values, label)

        history_pixel_values = torch.stack(history_frames)
        segmentation_history = torch.stack(history_segmentations) if needs_segmentation_history else None
        timestamps = torch.tensor(history_timestamps + [timestamp], dtype=torch.float64)

        sample = (
            pixel_values,
            segmentation,
            segmentation_history,
            history_pixel_values,
            timestamps,
            torch.tensor(label, dtype=torch.float32),
        )
        extras = {
            name: value for name, value in (
                ("teacher_structural_heatmap", teacher_structural_heatmap), ("global_token", global_token),
                ("teacher_coarse_heatmap", teacher_coarse_heatmap), ("teacher_heatmap", teacher_heatmap),
            )
            if value is not None
        }
        if extras:
            sample += (extras,)
        return sample


def collate_batch(batch):
    """Like torch's default DataLoader collate, but tolerates `segmentation_history`
    being None for every sample in the batch (see RoadSnowDataset.__getitem__ with
    track_loaded_filenames on) -- torch's default_collate can't stack a batch of
    Nones, so that field is instead passed through as a single None. A 7th
    field (a dict of extras: the structural teacher heatmap with
    teacher_structural_heatmap_dir set, the global token with global_token_dir
    set, the coarse teacher heatmap with teacher_coarse_heatmap_dir set, the
    teacher heatmap with teacher_heatmap_dir set) is stacked key by key."""
    pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels, *extras = zip(*batch)
    return (
        torch.stack(pixel_values),
        torch.stack(segmentation),
        None if segmentation_history[0] is None else torch.stack(segmentation_history),
        torch.stack(history_pixel_values),
        torch.stack(timestamps),
        torch.stack(labels),
    ) + tuple({name: torch.stack([sample[name] for sample in field]) for name in field[0]} for field in extras)


def parse_camera_and_timestamp(filename):
    """`<label..>_cam_<id>_<timestamp>.<ext>` -> (camera, timestamp), where
    `<label..>` is an arbitrary number of leading `_`-separated segments (e.g.
    `4_3_cam_...`). Also accepts filenames with no label prefix at all, i.e.
    `cam_<id>_<timestamp>.<ext>`."""
    stem = Path(filename).stem
    stem = stem[stem.index("cam"):]
    camera, timestamp = stem.rsplit("_", 1)
    return camera, int(timestamp)
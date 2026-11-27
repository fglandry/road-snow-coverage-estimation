"""Score saved teacher heatmaps (<teacher>/teacher_heatmaps/<split>/*.pt) with the same
test metrics train.py prints for a model: MAE of the road average vs the label, and
utils/structure_metrics.py's image_correlation, edge_alignment, heat_std, amplitude,
weighted_correlation, weighted_alignment.

Works for any teacher folder in that format: ExCEL maps (checkpoints/excel_tse*/par|nopar)
and a trained teacher whose maps train.py precomputed (e.g. after run B starts,
checkpoints/DV_20261027_201109_teacher/best). Scoring every teacher this way gives a
teacher-vs-teacher comparison on the same images with the same code.

The saved maps are wrapped in a stand-in "model" so evaluate_structure runs unchanged; the
grid it pools on is the teacher's own (teacher_heatmaps/config.json), as for a real model.

Run from the repo root (snow env), e.g.:
    python score_teacher_maps.py checkpoints/excel_tse_448/par checkpoints/excel_tse_448/nopar
"""

import argparse
from pathlib import Path

import torch
from PIL import ImageFile
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from dataset import RoadSnowDataset, collate_batch
from utils.structure_metrics import evaluate_structure
from utils.teacher_heatmaps import teacher_grid_shape

ImageFile.LOAD_TRUNCATED_IMAGES = True
DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"


class SavedMaps(torch.nn.Module):
    """Returns the precomputed teacher heatmap passed in by the dataset, like a model would."""

    def __init__(self, grid_shape, score_max=10.0):
        super().__init__()
        self.grid_shape, self.score_max = grid_shape, score_max

    def forward(self, pixel_values, segmentation, teacher_structural_heatmap=None, **kwargs):
        heatmap = teacher_structural_heatmap
        preds = (heatmap * segmentation).sum(dim=(1, 2)) / segmentation.sum(dim=(1, 2)).clamp(min=1e-6)
        return None, preds, heatmap


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("teachers", nargs="+", help="teacher folders containing teacher_heatmaps/")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--model", default="google/vit-base-patch16-224-in21k",
                        help="image processor for loading the images (train.py's --model default)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_processor = AutoImageProcessor.from_pretrained(args.model)
    for teacher in args.teachers:
        grid = teacher_grid_shape(teacher)
        if grid is None:
            print(f"\n=== {teacher}: no teacher_heatmaps/config.json, skipped")
            continue
        maps_dir = Path(teacher) / "teacher_heatmaps" / args.split
        dataset = RoadSnowDataset(Path(args.dataset_dir) / args.split, image_processor, history_len=0,
                                  teacher_structural_heatmap_dir=maps_dir)
        missing = [p.name for p in dataset.paths if not (maps_dir / f"{p.stem}.pt").exists()]
        if missing:
            print(f"\n=== {teacher}: {len(missing)} maps missing (e.g. {missing[0]}), skipped")
            continue
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_batch)
        model = SavedMaps(grid).to(device)

        abs_err, n = 0.0, 0
        with torch.no_grad():
            for pixel_values, segmentation, _, _, _, labels, extras in loader:
                _, preds, _ = model(pixel_values, segmentation.to(device),
                                    teacher_structural_heatmap=extras["teacher_structural_heatmap"].to(device))
                abs_err += (preds.cpu() - labels).abs().sum().item()
                n += len(labels)

        s = evaluate_structure(model, loader, device, image_processor.image_mean, image_processor.image_std,
                               out_path=Path(teacher) / f"structure_metrics_{args.split}.csv", paths=dataset.paths)
        print(f"\n=== {teacher}  (grid {grid[0]}x{grid[1]}, {args.split}, n={n})")
        print(f"{args.split}_mae={abs_err / n:.4f}")
        print(f"{args.split}_image_correlation={s['image_correlation']:.4f} (n={s['n_correlation']}) "
              f"{args.split}_edge_alignment={s['edge_alignment']:.4f} (n={s['n_alignment']}) "
              f"{args.split}_heatmap_std={s['heat_std']:.4f} {args.split}_amplitude={s['amplitude']:.4f} "
              f"{args.split}_weighted_correlation={s['weighted_correlation']:.4f} "
              f"{args.split}_weighted_alignment={s['weighted_alignment']:.4f} "
              f"of {s['n_images']} images, skipped: {s['skipped']}")


if __name__ == "__main__":
    main()

"""Evaluate a trained checkpoint on the test split and report MAE.

Loads a model + image processor saved by train.py (via save_pretrained) and
runs it over dataset/stratified/test, reporting MSE and MAE against the
`<label>_` filename prefix.
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.model import load_checkpoint
from train import DATASET_DIR, RAW_DATASET_DIR, RoadSnowDataset, run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best", help="Directory of a saved model + image processor")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Directory containing train/val/test subfolders")
    parser.add_argument("--history-dir", default=str(RAW_DATASET_DIR), help="Directory of per-camera subfolders holding every raw frame, for historical context")
    parser.add_argument("--history-len", type=int, default=10, help="Number of past frames to feed the model alongside the current one")
    parser.add_argument("--encoder-only", action="store_true", help="The checkpoint is a single-frame SnowCoverageEmbeddingRegressor rather than the temporal SnowCoverageRegressor")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mask-pixel-values-with-segmentation", action="store_true", help="Zero out the parts of pixel_values and history_pixel_values that fall outside the segmentation mask before encoding")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, image_processor = load_checkpoint(args, args.checkpoint, device)

    test_set = RoadSnowDataset(
        Path(args.dataset_dir) / "test", image_processor, args.history_dir, args.history_len,
        mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    test_loss, test_mae = run_epoch(model, test_loader, device)
    print(f"test_loss={test_loss:.4f} test_mae={test_mae:.4f}")


if __name__ == "__main__":
    main()

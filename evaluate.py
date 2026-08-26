"""Evaluate a trained checkpoint on the test split and report MAE.

Loads a model + image processor saved by train.py (via save_pretrained) and
runs it over dataset/stratified/test, reporting MSE and MAE against the
`<label>_` filename prefix.
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

from train import DATASET_DIR, RoadSnowDataset, run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best", help="Directory of a saved model + image processor")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Directory containing train/val/test subfolders")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    image_processor = AutoImageProcessor.from_pretrained(args.checkpoint)
    model = AutoModelForImageClassification.from_pretrained(args.checkpoint)
    model.to(device)

    test_set = RoadSnowDataset(Path(args.dataset_dir) / "test", image_processor)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    test_loss, test_mae = run_epoch(model, test_loader, device)
    print(f"test_loss={test_loss:.4f} test_mae={test_mae:.4f}")


if __name__ == "__main__":
    main()

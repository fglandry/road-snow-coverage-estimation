"""Train an image regression model to estimate road snow coverage.

Reads images from `dataset/stratified/{train,val,test}`, where each filename
is prefixed with `<label>_` (the snow coverage class/score to regress). Any
Hugging Face image-classification checkpoint can be used as the backbone via
--model (e.g. a ViT, DeiT, or Swin checkpoint) so new architectures can be
swapped in later without touching the training loop.
"""

import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


class RoadSnowDataset(Dataset):
    """Images labeled by a `<label>_` filename prefix, regressed as a float."""

    def __init__(self, split_dir, image_processor):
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
        self.image_processor = image_processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        label = float(path.name.split("_", 1)[0])
        image = Image.open(path).convert("RGB")
        pixel_values = self.image_processor(image, return_tensors="pt")["pixel_values"][0]
        return pixel_values, torch.tensor(label, dtype=torch.float32)


def build_model(model_name):
    """
    Supported models: "google/vit-base-patch16-224-in21k"
    """
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(
        model_name, num_labels=1, problem_type="regression", ignore_mismatched_sizes=True
    )
    return model, image_processor


def run_epoch(model, loader, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, total_abs_err, n = 0.0, 0.0, 0

    with torch.set_grad_enabled(train):
        for pixel_values, labels in tqdm(loader, leave=False):
            pixel_values, labels = pixel_values.to(device), labels.to(device)
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_abs_err += (outputs.logits.squeeze(-1) - labels).abs().sum().item()
            n += batch_size

    return total_loss / n, total_abs_err / n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/convnext-tiny-224", help="Hugging Face model checkpoint")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Directory containing train/val/test subfolders")
    parser.add_argument("--output-dir", default="checkpoints", help="Where to save the best checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, image_processor = build_model(args.model)
    model.to(device)

    dataset_dir = Path(args.dataset_dir)
    train_set = RoadSnowDataset(dataset_dir / "train", image_processor)
    val_set = RoadSnowDataset(dataset_dir / "val", image_processor)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    run_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_mae = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_mae = run_epoch(model, val_loader, device)
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_mae={train_mae:.4f} "
            f"val_loss={val_loss:.4f} val_mae={val_mae:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(run_dir / "best")
            image_processor.save_pretrained(run_dir / "best")
            print(f"  saved new best checkpoint (val_loss={val_loss:.4f})")

    if best_val_loss == float("inf"):
        print("no checkpoint was saved (val_loss never improved); skipping test evaluation")
        return

    best_model = AutoModelForImageClassification.from_pretrained(run_dir / "best").to(device)
    test_set = RoadSnowDataset(dataset_dir / "test", image_processor)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loss, test_mae = run_epoch(best_model, test_loader, device)
    print(f"test_loss={test_loss:.4f} test_mae={test_mae:.4f}")


if __name__ == "__main__":
    main()

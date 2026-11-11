"""Visualizes HeatmapRegressor's dense per-pixel snow-level predictions next
to the original image, for --use-heatmap-regressor --test-only-path --debug
runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from dataset import collate_batch


def _unnormalize(pixel_values, image_mean, image_std):
    mean = torch.tensor(image_mean).view(-1, 1, 1)
    std = torch.tensor(image_std).view(-1, 1, 1)
    image = (pixel_values.cpu() * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def visualize_heatmaps(model, test_set, device, out_dir,
                        image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5)):
    """Runs `model` (a HeatmapRegressor) over every sample of `test_set` one at
    a time, saving (one PNG per sample) the original image next to its
    predicted snow-level heatmap. Uses a fixed 0-score_max color scale (rather
    than each image's own min/max) so colors are directly comparable across
    images, and overlays the segmentation mask's boundary on the heatmap so
    it's clear which area was averaged into `preds`. A third panel shows the
    same heatmap on its own min-max scale, so variations too small to see on
    the fixed scale are visible."""
    out_dir = Path(out_dir) / "heatmaps"
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_batch)

    was_training = model.training
    model.eval()
    n = 0
    with torch.no_grad():
        for idx, (pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels, *extras) in enumerate(loader):
            pixel_values = pixel_values.to(device)
            segmentation = segmentation.to(device)
            # optional extras (e.g. cached global_token, see dataset.RoadSnowDataset)
            extra = {name: value.to(device) for name, value in extras[0].items()} if extras else {}

            # labels: needed by oracle_global_token models
            _, preds, heatmap = model(pixel_values=pixel_values, segmentation=segmentation, labels=labels.to(device), **extra)

            image = _unnormalize(pixel_values[0], image_mean, image_std)
            mask = segmentation[0].cpu().numpy()
            heat = heatmap[0].cpu().numpy()

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(image)
            axes[0].set_title(f"sample {idx}  label={labels.item():.2f}")
            axes[0].axis("off")

            im = axes[1].imshow(heat, cmap="coolwarm", vmin=0, vmax=model.score_max)
            if mask.max() > mask.min():
                axes[1].contour(mask, levels=[0.5], colors="lime", linewidths=1)
            axes[1].set_title(f"heatmap  preds={preds.item():.2f}")
            axes[1].axis("off")
            fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

            # same heatmap, own min-max scale (over the road when there is one)
            road_heat = heat[mask > 0.5] if (mask > 0.5).any() else heat.ravel()
            low, high = float(road_heat.min()), float(road_heat.max())
            im = axes[2].imshow(heat, cmap="coolwarm", vmin=low, vmax=max(high, low + 1e-6))
            if mask.max() > mask.min():
                axes[2].contour(mask, levels=[0.5], colors="lime", linewidths=1)
            axes[2].set_title(f"auto-scaled  road range={high - low:.3f}")
            axes[2].axis("off")
            fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

            fig.tight_layout()
            out_path = out_dir / f"sample_{idx:04d}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path)
            plt.close(fig)
            n = idx + 1

    model.train(was_training)
    print(f"  heatmap viz: saved {n} visualizations to {out_dir}")

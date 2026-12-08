"""Visualizes HeatmapRegressor's dense per-pixel snow-level predictions next
to the original image, for --use-heatmap-regressor --test-only-path --debug
runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import torch
from torch.utils.data import DataLoader

from dataset import collate_batch


def _unnormalize(pixel_values, image_mean, image_std):
    mean = torch.tensor(image_mean).view(-1, 1, 1)
    std = torch.tensor(image_std).view(-1, 1, 1)
    image = (pixel_values.cpu() * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def _colorbar_axis(ax):
    """Carves a colorbar axis off the right of `ax`. Done for every panel
    (hidden on the image panel) so all panels end up exactly the same size."""
    return make_axes_locatable(ax).append_axes("right", size="5%", pad=0.08)


def visualize_heatmaps(model, test_set, device, out_dir,
                        image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
                        show_auto_scaled=False):
    """Runs `model` (a HeatmapRegressor) over every sample of `test_set` one at
    a time, saving (one PNG per sample) the original image next to its
    predicted snow-level heatmap. Uses a fixed 0-score_max color scale (rather
    than each image's own min/max) so colors are directly comparable across
    images, and overlays the segmentation mask's boundary on the heatmap so
    it's clear which area was averaged into `preds`. Values are shown in %
    (0 = 0%, score_max = 100%). If `show_auto_scaled`, a third panel shows the
    same heatmap on its own min-max scale, so variations too small to see on
    the fixed scale are visible."""
    pct = 100.0 / model.score_max  # label units -> %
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
            heat = heatmap[0].cpu().numpy() * pct

            n_panels = 3 if show_auto_scaled else 2
            fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))

            axes[0].imshow(image)
            axes[0].set_title(f"sample {idx}  label={labels.item() * pct:.0f}%")
            axes[0].axis("off")
            _colorbar_axis(axes[0]).axis("off")  # same width as the heatmap's colorbar

            im = axes[1].imshow(heat, cmap="coolwarm", vmin=0, vmax=100)
            if mask.max() > mask.min():
                axes[1].contour(mask, levels=[0.5], colors="lime", linewidths=1)
            axes[1].set_title(f"coverage map  preds={preds.item() * pct:.1f}%")
            axes[1].axis("off")
            fig.colorbar(im, cax=_colorbar_axis(axes[1]), format="%d%%")

            # same heatmap, own min-max scale (over the road when there is one)
            if show_auto_scaled:
                road_heat = heat[mask > 0.5] if (mask > 0.5).any() else heat.ravel()
                low, high = float(road_heat.min()), float(road_heat.max())
                im = axes[2].imshow(heat, cmap="coolwarm", vmin=low, vmax=max(high, low + 1e-6))
                if mask.max() > mask.min():
                    axes[2].contour(mask, levels=[0.5], colors="lime", linewidths=1)
                axes[2].set_title(f"auto-scaled  road range={high - low:.1f}%")
                axes[2].axis("off")
                fig.colorbar(im, cax=_colorbar_axis(axes[2]), format="%.0f%%")

            fig.tight_layout()
            out_path = out_dir / f"sample_{idx:04d}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path)
            plt.close(fig)
            n = idx + 1

    model.train(was_training)
    print(f"  heatmap viz: saved {n} visualizations to {out_dir}")

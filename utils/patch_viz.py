"""Visualizes which patches of the current frame SnowCoverageRegressor's
PatchRegressor actually used (the ones that "fit into" the segmentation mask,
per _extract_patches's greedy placement), overlaid on both the RGB image and
the segmentation mask, for --debug runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle


def _unnormalize(pixel_values, image_mean, image_std):
    mean = torch.tensor(image_mean).view(-1, 1, 1)
    std = torch.tensor(image_std).view(-1, 1, 1)
    image = (pixel_values.cpu() * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def _draw_patch_boxes(ax, patch_size, positions):
    for row, col in positions:
        ax.add_patch(Rectangle((col, row), patch_size, patch_size, fill=False, edgecolor="lime", linewidth=1.5))


def visualize_patches(pixel_values, segmentation, patch_size, positions, out_path,
                       image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5), title=None):
    """Single sample. pixel_values: (3, H, W), already normalized. segmentation:
    (H, W). positions: that sample's list of (row, col) top-left corners, as
    returned by SnowCoverageRegressor._extract_patches."""
    image = _unnormalize(pixel_values, image_mean, image_std)
    mask = segmentation.cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(image)
    axes[0].set_title(f"RGB + {len(positions)} used patch(es)")
    _draw_patch_boxes(axes[0], patch_size, positions)
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("segmentation + used patches")
    _draw_patch_boxes(axes[1], patch_size, positions)
    axes[1].axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def visualize_patches_batch(pixel_values, segmentation, patch_size, positions, out_dir,
                             start_index=0, image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5)):
    """pixel_values: (batch, 3, H, W), segmentation: (batch, H, W), positions:
    list (length batch) of that sample's (row, col) list. Saves one PNG per
    sample to out_dir/sample_<index>.png (index starting at `start_index`, so
    repeated calls across batches don't overwrite each other) and returns the
    next unused index."""
    out_dir = Path(out_dir)
    index = start_index
    for b in range(pixel_values.shape[0]):
        visualize_patches(
            pixel_values[b], segmentation[b], patch_size, positions[b],
            out_path=out_dir / f"sample_{index:05d}.png",
            image_mean=image_mean, image_std=image_std,
        )
        index += 1
    return index

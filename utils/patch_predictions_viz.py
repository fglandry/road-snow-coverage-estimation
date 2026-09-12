"""Visualizes each qualifying patch's own PatchRegressor prediction (color-coded
by value) next to the original image, for inspecting what the patch
regressor(s) actually predict across the road -- meant for
--use-patch-regressor --test-only-path --debug runs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from torch.utils.data import DataLoader

from dataset import collate_batch


def _unnormalize(pixel_values, image_mean, image_std):
    mean = torch.tensor(image_mean).view(-1, 1, 1)
    std = torch.tensor(image_std).view(-1, 1, 1)
    image = (pixel_values.cpu() * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def _patch_predictions(model, pixel_values, segmentation, patch_regressor, patch_size):
    """Single sample: pixel_values (3, H, W), segmentation (H, W). Returns
    (positions, scores) -- that sample's list of (row, col) top-left corners
    (per model._extract_patches) and the matching PatchRegressor score for
    each, in the same order. ([], None) if nothing qualified."""
    patches, _, positions = model._extract_patches(
        pixel_values.unsqueeze(0), segmentation.unsqueeze(0), patch_size,
        model.patch_coverage_threshold, max_patches=model.max_patches_per_image,
    )
    if patches is None:
        return [], None

    if patches.shape[-1] != patch_regressor.image_size:
        patches = F.interpolate(
            patches, size=(patch_regressor.image_size, patch_regressor.image_size),
            mode="bilinear", align_corners=False,
        )
    scores = patch_regressor(patches)
    return positions[0], scores.cpu()


def _plot_patch_predictions(ax, patch_size, positions, scores, vmin=0, vmax=10, cmap="coolwarm"):
    # fixed scale (matching PatchRegressor's [0, score_max] output range) rather
    # than per-image min/max, so colors are directly comparable across images
    mappable = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    for (row, col), score in zip(positions, scores.tolist()):
        color = mappable.to_rgba(score)
        ax.add_patch(Rectangle((col, row), patch_size, patch_size, facecolor=color, edgecolor="black", linewidth=0.5, alpha=0.8))
    return mappable


def visualize_patch_predictions(model, test_set, device, out_dir,
                                 image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5)):
    """Runs over every sample of `test_set` one at a time, saving (one PNG per
    sample) the original image alongside a color-coded map of each qualifying
    patch's own prediction -- one panel per active patch regressor
    (self.patch_regressor at patch_size, plus self.patch_regressor_2 at
    patch_size_2 if that's enabled). No-op if `model` has no patch regressor."""
    if not getattr(model, "use_patch_regressor", False):
        print("  patch prediction viz: model has no patch regressor, skipping")
        return

    regressors = [(model.patch_regressor, model.patch_size, "patch_regressor")]
    if getattr(model, "patch_size_2", None) is not None:
        regressors.append((model.patch_regressor_2, model.patch_size_2, "patch_regressor_2"))

    out_dir = Path(out_dir) / "patch_predictions"
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_batch)

    was_training = model.training
    model.eval()
    n = 0
    with torch.no_grad():
        for idx, (pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels) in enumerate(loader):
            pixel_values = pixel_values.to(device)
            segmentation = segmentation.to(device)

            fig, axes = plt.subplots(1, 1 + len(regressors), figsize=(5 * (1 + len(regressors)), 5))

            image = _unnormalize(pixel_values[0], image_mean, image_std)
            axes[0].imshow(image)
            axes[0].set_title(f"sample {idx}  label={labels.item():.2f}")
            axes[0].axis("off")

            mask = segmentation[0].cpu().numpy()
            for panel, (patch_regressor, patch_size, name) in enumerate(regressors, start=1):
                ax = axes[panel]
                ax.imshow(mask, cmap="gray", vmin=0, vmax=1)
                positions, scores = _patch_predictions(model, pixel_values[0], segmentation[0], patch_regressor, patch_size)
                if scores is not None and scores.numel() > 0:
                    mappable = _plot_patch_predictions(ax, patch_size, positions, scores)
                    fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(f"{name} ({patch_size}px) predictions")
                ax.axis("off")

            fig.tight_layout()
            out_path = out_dir / f"sample_{idx:04d}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path)
            plt.close(fig)
            n = idx + 1

    model.train(was_training)
    print(f"  patch prediction viz: saved {n} visualizations to {out_dir}")

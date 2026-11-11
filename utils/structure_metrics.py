"""Test-time structure metrics for HeatmapRegressor: whether its heatmap
follows the image's structure, which MSE on the road average can't tell.
Both are proxies -- there are no ground-truth heatmaps -- best read
relatively (model vs model on the same test set), not as accuracy:

  - image_correlation: Spearman correlation, over road cells, between the
    heatmap and the image's grayscale brightness (BT.601 luma in [0, 1]), or
    with use_whiteness=True its whiteness (min of R, G, B, i.e. HSV
    V * (1 - S): bright and unsaturated, like snow). Fooled by white lane
    markings, glare on wet asphalt and snow in shadow, so a correct heatmap
    doesn't reach 1, and a pure brightness detector would score well.
  - edge_alignment: Spearman correlation, over pairs of neighboring road
    cells, between how much the heatmap changes and how much the image
    changes -- > 0 when the heatmap's transitions sit on image edges rather
    than in uniform areas. Biased upward for models trained with
    smooth_weight > 0, which optimizes something close to it.

Both work on the model's own logit grid (an upsampled heatmap holds no finer
detail), with the heatmap and the image averaged over the road pixels of
each cell, and count only cells at least half on the road. Images labeled 0
or score_max (correct heatmap is flat), with a flat heatmap, or with too few
road cells are skipped and counted separately.

Both are rank correlations, blind to amplitude: a heatmap that varies by a
few hundredths of a point (invisible on a 0-score_max color scale) can
score as high as one with clear structure. heat_std (std of the heatmap over
road cells, in label units) reports that amplitude alongside them, and three
amplitude-aware scores fold it in (the raw scores above are unchanged):

  - amplitude: heat_std / sqrt(label * (score_max - label)), the largest std
    a heatmap in [0, score_max] with mean `label` can have (road split into
    fully snowy and fully bare cells). ~0 for a flat heatmap, 1 at the
    maximum contrast the label allows; a correct heatmap stays below 1
    (partial cover within cells lowers the std), so read it relatively.
  - weighted_correlation = image_correlation * amplitude
  - weighted_alignment = edge_alignment * amplitude
"""

import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

MIN_ROAD_FRACTION = 0.5  # a cell counts as road when at least this much of it is
MIN_CELLS = 3            # fewer road cells (or pairs): correlation not computed
FLAT_STD = 1e-3          # heatmap std over road cells below this * score_max: flat


def _spearman(a, b):
    """Spearman rank correlation of two 1D tensors (ties broken by order),
    nan if either is constant."""
    ranks = [x.argsort().argsort().float() for x in (a, b)]
    ra, rb = (r - r.mean() for r in ranks)
    denominator = ra.norm() * rb.norm()
    return (ra @ rb / denominator).item() if denominator > 0 else math.nan


def _road_pool(x, segmentation, size):
    """(batch, C, H, W) -> (batch, C, h, w) averaged over each cell's road
    pixels, plus the (batch, h, w) road fraction of each cell."""
    road = F.adaptive_avg_pool2d(segmentation.unsqueeze(1), size)
    pooled = F.adaptive_avg_pool2d(x * segmentation.unsqueeze(1), size) / road.clamp(min=1e-6)
    return pooled, road.squeeze(1)


def _image_metrics(heat, brightness, image, road, label, score_max):
    """(image_correlation, edge_alignment, heat_std, heat_range, skip reason
    or None) for one sample: heat/brightness (h, w), image (3, h, w), road
    (h, w) fraction. heat_std/heat_range are over road cells, also for
    skipped images (nan with fewer than 2 road cells)."""
    on_road = road >= MIN_ROAD_FRACTION
    road_heat = heat[on_road]
    if len(road_heat) >= 2:
        heat_std, heat_range = road_heat.std().item(), (road_heat.max() - road_heat.min()).item()
    else:
        heat_std = heat_range = math.nan
    if label <= 0 or label >= score_max:
        return math.nan, math.nan, heat_std, heat_range, "label 0 or max"
    if on_road.sum() < MIN_CELLS:
        return math.nan, math.nan, heat_std, heat_range, "too little road"
    if heat_std < FLAT_STD * score_max:
        return math.nan, math.nan, heat_std, heat_range, "flat heatmap"

    correlation = _spearman(heat[on_road], brightness[on_road])

    heat_changes, image_changes = [], []
    neighbor_pairs = (
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),  # vertical
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),  # horizontal
    )
    for first, second in neighbor_pairs:
        pair = on_road[first] & on_road[second]
        heat_changes.append((heat[second] - heat[first]).abs()[pair])
        image_changes.append((image[(slice(None), *second)] - image[(slice(None), *first)]).abs().mean(dim=0)[pair])
    heat_changes, image_changes = torch.cat(heat_changes), torch.cat(image_changes)
    alignment = _spearman(heat_changes, image_changes) if len(heat_changes) >= MIN_CELLS else math.nan
    return correlation, alignment, heat_std, heat_range, None


@torch.no_grad()
def evaluate_structure(model, loader, device, image_mean, image_std, out_path=None, paths=None,
                       use_whiteness=False):
    """Runs `model` (a HeatmapRegressor, eval mode) over `loader` and
    returns the mean image_correlation and edge_alignment over the images
    that qualify (see the module docstring), with counts, and the mean
    heat_std, amplitude, weighted_correlation and weighted_alignment over
    those same images. image_correlation
    uses grayscale brightness, or whiteness with `use_whiteness`. With `out_path`,
    also writes the per-image values as CSV (`paths`: the dataset's image
    paths, in loader order -- shuffle=False -- for its first column)."""
    was_training = model.training
    model.eval()
    mean = torch.tensor(image_mean, device=device).view(1, -1, 1, 1)
    std = torch.tensor(image_std, device=device).view(1, -1, 1, 1)
    luma = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, -1, 1, 1)
    rows, skipped = [], {}

    for pixel_values, segmentation, _, _, _, labels, *extras in tqdm(loader, desc="structure metrics", leave=False):
        pixel_values, segmentation = pixel_values.to(device), segmentation.to(device)
        extra = {name: value.to(device) for name, value in extras[0].items()} if extras else {}
        # labels: needed by oracle_global_token models
        _, _, heatmap = model(pixel_values=pixel_values, segmentation=segmentation, labels=labels.to(device), **extra)

        size = model.grid_shape
        image = (pixel_values * std + mean).clamp(0, 1)  # (batch, 3, H, W) in [0, 1]
        if use_whiteness:
            brightness = image.min(dim=1, keepdim=True).values
        else:  # BT.601 luma
            brightness = (image * luma).sum(dim=1, keepdim=True)
        pooled, road = _road_pool(torch.cat([heatmap.unsqueeze(1), brightness, image], dim=1), segmentation, size)
        for heat, bright, img, cell_road, label in zip(pooled[:, 0], pooled[:, 1], pooled[:, 2:], road, labels.tolist()):
            correlation, alignment, heat_std, heat_range, reason = _image_metrics(
                heat, bright, img, cell_road, label, model.score_max)
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                amplitude = math.nan
            else:  # label strictly between 0 and score_max here
                amplitude = heat_std / math.sqrt(label * (model.score_max - label))
            rows.append((label, correlation, alignment, heat_std, heat_range,
                         amplitude, correlation * amplitude, alignment * amplitude, reason or ""))

    model.train(was_training)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "label", "image_correlation", "edge_alignment", "heat_std", "heat_range",
                             "amplitude", "weighted_correlation", "weighted_alignment", "skipped"])
            for i, row in enumerate(rows):
                writer.writerow([Path(paths[i]).name if paths is not None else i, *row])

    def mean_of(index, scored_only=False):
        values = [row[index] for row in rows
                  if not math.isnan(row[index]) and not (scored_only and row[-1])]
        return (sum(values) / len(values) if values else math.nan), len(values)

    (correlation, n_correlation), (alignment, n_alignment) = mean_of(1), mean_of(2)
    heat_std, _ = mean_of(3, scored_only=True)  # over the images the correlations were computed on
    (amplitude, _), (weighted_correlation, _), (weighted_alignment, _) = mean_of(5), mean_of(6), mean_of(7)
    return {"image_correlation": correlation, "edge_alignment": alignment, "heat_std": heat_std,
            "amplitude": amplitude, "weighted_correlation": weighted_correlation,
            "weighted_alignment": weighted_alignment,
            "n_correlation": n_correlation, "n_alignment": n_alignment, "n_images": len(rows), "skipped": skipped}

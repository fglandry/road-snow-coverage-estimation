"""Precomputes HeatmapRegressor's frozen global encoder tokens (its
use_global_encoder_token) for every image of the dataset, so training can
load them from disk instead of running the global encoder every step.

Tokens are saved as float32 (hidden_size,) tensors, one file per image, at
<global_encoder_checkpoint>/global_tokens[_masked]/<split>/<image stem>.pt
(see global_token_dir), next to a config.json recording the image processor
they were computed with.
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RoadSnowDataset, collate_batch


def global_token_dir(global_encoder_checkpoint, split, mask_pixel_values_with_segmentation=False):
    """Where the global tokens for `split` are stored -- masked inputs give
    different tokens, so they get their own folder."""
    folder = "global_tokens_masked" if mask_pixel_values_with_segmentation else "global_tokens"
    return Path(global_encoder_checkpoint) / folder / split


def _processor_config(image_processor):
    return {
        "image_mean": list(image_processor.image_mean),
        "image_std": list(image_processor.image_std),
        "size": dict(image_processor.size),
    }


@torch.no_grad()
def precompute_global_tokens(global_encoder, image_processor, global_encoder_checkpoint, dataset_dir, device,
                             splits=("train", "val", "test"), batch_size=8, num_workers=4,
                             mask_pixel_values_with_segmentation=False, overwrite=False):
    """Runs `global_encoder` (frozen, see heatmap_model.load_global_encoder_model) over
    every image of `splits` (without augmentation), with the same
    image_processor the model's inputs use, and saves its tokens. Images that
    already have a saved token are skipped unless `overwrite`. A cache built
    with a different image processor raises instead of being reused."""
    global_encoder.eval()
    config = _processor_config(image_processor)

    for split in splits:
        out_dir = global_token_dir(global_encoder_checkpoint, split, mask_pixel_values_with_segmentation)
        config_path = out_dir / "config.json"
        if config_path.exists() and not overwrite and json.loads(config_path.read_text()) != config:
            raise ValueError(f"{out_dir} holds global tokens computed with a different image processor "
                             f"({config_path}); delete that folder to recompute them")

        dataset = RoadSnowDataset(
            Path(dataset_dir) / split, image_processor, history_len=0,
            mask_pixel_values_with_segmentation=mask_pixel_values_with_segmentation,
        )
        if not overwrite:
            dataset.paths = [p for p in dataset.paths if not (out_dir / f"{Path(p).stem}.pt").exists()]
        if not dataset.paths:
            print(f"  {split}: all global tokens already saved")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2))
        # shuffle=False: batch i holds dataset.paths[i * batch_size:(i + 1) * batch_size]
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_batch)
        start = 0
        for pixel_values, segmentation, *_ in tqdm(loader, desc=f"global tokens ({split})", leave=False):
            tokens = global_encoder.encode(pixel_values.to(device), segmentation.to(device))
            for path, token in zip(dataset.paths[start:start + len(tokens)], tokens):
                torch.save(token.float().cpu().clone(), out_dir / f"{Path(path).stem}.pt")
            start += len(tokens)
        print(f"  {split}: saved {start} global tokens to {out_dir}")

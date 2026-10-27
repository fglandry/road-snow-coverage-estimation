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

import matplotlib

matplotlib.use("Agg")
import torch
from torch.utils.data import DataLoader
from PIL import ImageFile
from tqdm import tqdm
from transformers import AutoImageProcessor

from dataset import RoadSnowDataset, collate_batch
from models.heatmap_model import HeatmapRegressor
from models.heatmap_model import load_checkpoint as load_heatmap_checkpoint, save_checkpoint as save_heatmap_checkpoint
from models.model import SnowCoverageRegressor, SnowCoverageEmbeddingRegressor
from models.model import load_checkpoint, save_checkpoint
from utils.attention_viz import visualize_temporal_attention
from utils.heatmap_viz import visualize_heatmaps
from utils.patch_predictions_viz import visualize_patch_predictions

DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"
RAW_DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "dataset"

ImageFile.LOAD_TRUNCATED_IMAGES = True


def build_model(args, history_len, pretrained_backbone=None):
    """
    Supported models: any Hugging Face vision backbone, e.g.
    "google/vit-base-patch16-224-in21k", "facebook/convnext-tiny-224"
    """
    image_processor = AutoImageProcessor.from_pretrained(args.model)
    if args.use_heatmap_regressor:
        model = HeatmapRegressor(use_segmentation_channel=args.use_segmentation_channel)
    elif args.encoder_only:
        model = SnowCoverageEmbeddingRegressor(args.model, args.use_segmentation_channel)
    else:
        model = SnowCoverageRegressor(
            args.model, history_len, pretrained_backbone=pretrained_backbone,
            use_segmentation_channel=args.use_segmentation_channel,
            pretrained_segmentation_backbone=args.pretrained_segmentation_backbone,
            dropout=args.dropout,
            use_patch_regressor=args.use_patch_regressor,
            patch_regressor_backbone=args.patch_regressor_backbone,
            patch_size=args.patch_size,
            patch_regressor_weight=args.patch_regressor_weight,
            patch_coverage_threshold=args.patch_coverage_threshold,
            max_patches_per_image=args.max_patches_per_image,
            patch_regressor_batch_size=args.patch_regressor_batch_size,
            patch_regressor_only=args.patch_regressor_only,
            pretrained_patch_regressor=args.pretrained_patch_regressor,
            pretrained_model=args.pretrained_model,
            patch_size_2=args.patch_size_2,
            pretrained_patch_regressor_2=args.pretrained_patch_regressor_2,
        )
    return model, image_processor


def run_epoch(model, loader, device, optimizer=None, add_segmentation_to_sequence=False, add_segmentation_history_to_sequence=False, segmentation_history_downsample_ratio=1, skip_history_pixel_values=False, debug=False):
    train = optimizer is not None
    model.train(train)
    total_loss, total_abs_err, n = 0.0, 0.0, 0

    with torch.set_grad_enabled(train):
        for pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels in tqdm(loader, leave=False):
            pixel_values = pixel_values.to(device)
            segmentation = segmentation.to(device)
            if segmentation_history is not None:
                segmentation_history = segmentation_history.to(device)
            history_pixel_values = history_pixel_values.to(device)
            timestamps = timestamps.to(device)
            labels = labels.to(device)
            loss, preds, *_ = model(
                pixel_values=pixel_values,
                history_pixel_values=history_pixel_values,
                timestamps=timestamps,
                segmentation=segmentation,
                segmentation_history=segmentation_history,
                labels=labels,
                add_segmentation_to_sequence=add_segmentation_to_sequence,
                add_segmentation_history_to_sequence=add_segmentation_history_to_sequence,
                segmentation_history_downsample_ratio=segmentation_history_downsample_ratio,
                skip_history_pixel_values=skip_history_pixel_values,
                debug=debug,
            )

            if train:
                if loss.requires_grad:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                else:
                    # e.g. --patch-regressor-only with a batch where no sample has
                    # a single qualifying patch: preds is a plain zero tensor with
                    # no grad_fn, so there's nothing to learn from this batch
                    print("  skipping optimizer step: loss has no grad_fn for this batch (no usable patches?)")

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_abs_err += (preds - labels).abs().sum().item()
            n += batch_size

    return total_loss / n, total_abs_err / n

def train(args, device, model, image_processor):
    # HeatmapRegressor has its own save/load_checkpoint (heatmap_model.py) since
    # it isn't part of the SnowCoverageRegressor/SnowCoverageEmbeddingRegressor
    # family model.py's load_checkpoint reconstructs from args.encoder_only
    if args.use_heatmap_regressor:
        save_model_checkpoint = save_heatmap_checkpoint
        load_model_checkpoint = lambda path, device: load_heatmap_checkpoint(path, device)
    else:
        save_model_checkpoint = save_checkpoint
        load_model_checkpoint = lambda path, device: load_checkpoint(args, path, device)

    dataset_dir = Path(args.dataset_dir)
    debug_dir = "debug_samples" if args.debug else None
    train_set = RoadSnowDataset(
        dataset_dir / "train", image_processor, args.history_dir, args.history_len, debug_dir,
        mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
        track_loaded_filenames=args.save_loaded_filenames,
        augment=args.augment,
    )
    val_set = RoadSnowDataset(
        dataset_dir / "val", image_processor, args.history_dir, args.history_len,
        mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
        track_loaded_filenames=args.save_loaded_filenames,
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_batch)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch)

    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=args.lr,
        weight_decay=1e-4
    )

    run_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_mae = run_epoch(
            model, train_loader, device, optimizer,
            add_segmentation_to_sequence=args.add_segmentation_to_sequence,
            add_segmentation_history_to_sequence=args.add_segmentation_history_to_sequence,
            segmentation_history_downsample_ratio=args.segmentation_history_downsample_ratio,
            skip_history_pixel_values=args.skip_history_pixel_values,
            debug=args.debug,
        )
        val_loss, val_mae = run_epoch(
            model, val_loader, device,
            add_segmentation_to_sequence=args.add_segmentation_to_sequence,
            add_segmentation_history_to_sequence=args.add_segmentation_history_to_sequence,
            segmentation_history_downsample_ratio=args.segmentation_history_downsample_ratio,
            skip_history_pixel_values=args.skip_history_pixel_values,
            debug=args.debug,
        )
        if args.save_loaded_filenames:
            train_set.save_loaded_filenames(run_dir, "train")
            val_set.save_loaded_filenames(run_dir, "val")
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_mae={train_mae:.4f} "
            f"val_loss={val_loss:.4f} val_mae={val_mae:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_model_checkpoint(model, image_processor, run_dir / "best")
            print(f"  saved new best checkpoint (val_loss={val_loss:.4f})")

        if args.save_every_epoch:
            save_model_checkpoint(model, image_processor, run_dir / f"epoch_{epoch}")
            print(f"  saved epoch {epoch} checkpoint")

    if best_val_loss == float("inf"):
        print("no checkpoint was saved (val_loss never improved); skipping test evaluation")
        return None, run_dir

    best_model, _ = load_model_checkpoint(run_dir / "best", device)
    return best_model, run_dir

def str_to_bool(value):
    """argparse type for flags passed as true/false (any case; also 1/0, yes/no)."""
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/vit-base-patch16-224-in21k", help="Hugging Face model checkpoint")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Directory containing train/val/test subfolders")
    parser.add_argument("--history-dir", default=str(RAW_DATASET_DIR), help="Directory of per-camera subfolders holding every raw frame, for historical context")
    parser.add_argument("--history-len", type=int, default=7, help="Number of past frames to feed the model alongside the current one")
    parser.add_argument("--output-dir", default="checkpoints", help="Where to save checkpoints (best, and per-epoch if --save-every-epoch)")
    parser.add_argument("--save-every-epoch", action="store_true", help="In addition to the best checkpoint, save one at the end of every epoch to <run_dir>/epoch_<N>")
    parser.add_argument("--epochs", type=int, default=30)
<<<<<<< HEAD
    parser.add_argument("--batch-size", type=int, default=8)
=======
    parser.add_argument("--batch-size", type=int, default=1)
>>>>>>> main
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout probability used in temporal_encoder and the post-backbone projection layers (proj, applied after _encode; segmentation_proj, applied after _encode_segmentation)")
    parser.add_argument("--use-patch-regressor", action="store_true", help="Run a separate small ViT (PatchRegressor, patch_model.py) over every non-overlapping --patch-size patch of the current frame that lies fully inside the segmentation mask; the average patch score is blended into preds by --patch-regressor-weight")
    parser.add_argument("--patch-regressor-backbone", default="facebook/convnext-tiny-224", help="Hugging Face checkpoint for PatchRegressor's ViT; defaults to --model if unset")
    parser.add_argument("--patch-size", type=int, default=16, help="Side length (pixels, in the already-resized pixel_values/segmentation space) of each non-overlapping tile checked against the segmentation mask for --use-patch-regressor")
    parser.add_argument("--patch-regressor-weight", type=float, default=0.3, help="Blend weight for the patch-regressor's per-sample average score: preds = (1-w)*preds + w*patch_avg")
    parser.add_argument("--patch-coverage-threshold", type=float, default=0.99, help="Minimum fraction of a tile's pixels that must be inside the segmentation mask for that tile to be used by --use-patch-regressor")
    parser.add_argument("--max-patches-per-image", type=int, default=96, help="Cap how many of a sample's qualifying patches (best-coverage-first) are actually run through PatchRegressor; unset means no cap")
    parser.add_argument("--patch-regressor-batch-size", type=int, default=16, help="Cap how many patches (across the whole flattened batch) go through a single PatchRegressor call; larger totals are split into sequential chunks. Unset means no cap (one call for all patches)")
    parser.add_argument("--patch-regressor-only", action="store_true", help="Predict purely from PatchRegressor's per-sample average, skipping self.backbone/temporal_encoder/history entirely. Requires --use-patch-regressor")
    parser.add_argument("--pretrained-patch-regressor", default=None, help="Path to a checkpoint dir (e.g. one trained with --use-patch-regressor --patch-regressor-only) whose patch_regressor weights should initialize this model's PatchRegressor; frozen after loading. Typically used with --use-patch-regressor set but --patch-regressor-only unset") # /home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260910_184802_16px_patch/best
    parser.add_argument("--pretrained-model", default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260911_101253_seq_base/best", help="Path to a checkpoint dir whose weights should warm-start this whole SnowCoverageRegressor (every submodule, not just one), loading only shape-matching tensors so a differently-configured model (e.g. different --history-len or --use-patch-regressor) still loads what it can. Unlike --pretrained-backbone etc., nothing gets frozen -- meant for continuing to train the whole model")
    parser.add_argument("--patch-size-2", type=int, default=None, help="If set, run a SECOND, independent PatchRegressor at this patch size (in addition to --patch-size) under --use-patch-regressor; results from both are combined via --combine-with-attention (required when this is set)")
    parser.add_argument("--pretrained-patch-regressor-2", default=None, help="Path to a checkpoint dir whose patch_regressor weights should initialize the SECOND PatchRegressor (--patch-size-2); frozen after loading, like --pretrained-patch-regressor")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true", help="Save a plot of the 10 history frames + current frame for every training sample fetched, to debug_samples/")
    parser.add_argument("--augment", action="store_true", help="Apply random data augmentation (horizontal flip, color jitter, small rotation) to pixel_values and history_pixel_values on the train split only; never applied to segmentation or segmentation_history")
    parser.add_argument("--save-loaded-filenames", action="store_true", help="Accumulate every image filename loaded (as a current or historical frame) for the train/val splits each epoch and for the test split after evaluation, writing each to <run_dir>/loaded_filenames_<split>.txt")
    parser.add_argument("--mask-pixel-values-with-segmentation", action="store_true", help="Zero out the parts of pixel_values and history_pixel_values that fall outside the segmentation mask before encoding")
    parser.add_argument("--encoder-only", type=str_to_bool, default=False, help="true/false: use the single-frame SnowCoverageEmbeddingRegressor instead of the temporal SnowCoverageRegressor")
    parser.add_argument("--use-heatmap-regressor", action="store_true", help="Use HeatmapRegressor (heatmap_model.py) instead: a ConvNeXt-Tiny + FPN model that predicts a dense per-pixel snow-level map, supervised by averaging it over the segmented (road) area only. Takes priority over --encoder-only; mutually exclusive with the SnowCoverageRegressor-specific flags (--use-patch-regressor, --add-segmentation-to-sequence, etc.), which it silently ignores. Reuses --use-segmentation-channel to choose [RGB, mask] (4ch) vs. mask-zeroed RGB (3ch) as input")
    parser.add_argument("--use-segmentation-channel", action="store_true", help="Feed the segmentation mask as a 4th input channel (alongside RGB) to the backbone(s)")
    parser.add_argument("--add-segmentation-to-sequence", action="store_true", help="Encode the current frame's segmentation mask (via the separate segmentation_backbone) and append it as an extra, non-temporal token in the transformer sequence")
    parser.add_argument("--add-segmentation-history-to-sequence", action="store_true", help="Encode every historical frame's segmentation mask (via segmentation_backbone) and append them as extra sequence tokens, sharing the RGB sequence's time embedding plus a learned modality vector")
    parser.add_argument("--segmentation-history-downsample-ratio", type=int, default=1, help="With --add-segmentation-history-to-sequence, only encode every Nth historical mask (anchored at the most recent one) instead of all --history-len of them, e.g. history-len=15 ratio=4 keeps 4 segmentation tokens; RGB history is unaffected")
    parser.add_argument("--skip-history-pixel-values", action="store_true", help="Don't encode history_pixel_values (the RGB history frames) into the sequence at all -- only the current RGB frame is used, alongside the segmentation history if --add-segmentation-history-to-sequence is also set")
    parser.add_argument("--test-only-path", default=None)
    parser.add_argument("--pretrained-backbone", \
                        default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260829_130505/best", \
                        help="Path to a checkpoint dir under checkpoints/ (e.g. checkpoints/<run>/best) whose backbone weights (from a SnowCoverageBasicRegressor or SnowCoverageRegressor run) should initialize this model's backbone")
    parser.add_argument("--pretrained-segmentation-backbone", 
                        default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260905_134326_segmented/best",
                        help="Path to a checkpoint dir under checkpoints/ (e.g. checkpoints/<run>/best) whose backbone weights should initialize this model's segmentation_backbone (used to encode segmentation masks); frozen after loading, like --pretrained-backbone")
    args = parser.parse_args()

    if args.encoder_only:
        args.batch_size = 16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, image_processor = build_model(args, args.history_len, args.pretrained_backbone)
    model.to(device)

    if args.test_only_path:
        if args.use_heatmap_regressor:
            best_model, _ = load_heatmap_checkpoint(Path(args.test_only_path), device)
        else:
            best_model, _ = load_checkpoint(args, Path(args.test_only_path), device)
        run_dir = Path(args.test_only_path)
    else:
        best_model, run_dir = train(args, device, model, image_processor)

    dataset_dir = Path(args.dataset_dir)
    test_set = RoadSnowDataset(
        dataset_dir / "test", image_processor, args.history_dir, args.history_len,
        mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
        track_loaded_filenames=args.save_loaded_filenames,
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch)
    test_loss, test_mae = run_epoch(
        best_model, test_loader, device,
        add_segmentation_to_sequence=args.add_segmentation_to_sequence,
        add_segmentation_history_to_sequence=args.add_segmentation_history_to_sequence,
        segmentation_history_downsample_ratio=args.segmentation_history_downsample_ratio,
        skip_history_pixel_values=args.skip_history_pixel_values,
        debug=args.debug,
    )
    if args.save_loaded_filenames:
        test_set.save_loaded_filenames(run_dir, "test")
    print(f"test_loss={test_loss:.4f} test_mae={test_mae:.4f}")

    #if args.debug and args.test_only_path:
    #    visualize_temporal_attention(
    #        best_model, test_set, device, run_dir,
    #        add_segmentation_to_sequence=args.add_segmentation_to_sequence,
    #        add_segmentation_history_to_sequence=args.add_segmentation_history_to_sequence,
    #        segmentation_history_downsample_ratio=args.segmentation_history_downsample_ratio,
    #        skip_history_pixel_values=args.skip_history_pixel_values,
    #    )

    if args.debug and args.test_only_path and args.use_patch_regressor and not args.use_heatmap_regressor:
        visualize_patch_predictions(best_model, test_set, device, run_dir)

    if args.debug and args.test_only_path and args.use_heatmap_regressor:
        visualize_heatmaps(best_model, test_set, device, run_dir)


if __name__ == "__main__":
    main()

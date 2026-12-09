"""Train an image regression model to estimate road snow coverage.

Reads images from `dataset/stratified/{train,val,test}`, where each filename
is prefixed with `<label>_` (the snow coverage class/score to regress). Any
Hugging Face image-classification checkpoint can be used as the backbone via
--model (e.g. a ViT, DeiT, or Swin checkpoint) so new architectures can be
swapped in later without touching the training loop.
"""

import argparse
import json
import math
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
from models.heatmap_model import HeatmapRegressor, load_global_encoder_model
from models.heatmap_model import load_checkpoint as load_heatmap_checkpoint, save_checkpoint as save_heatmap_checkpoint
from models.model import SnowCoverageRegressor, SnowCoverageEmbeddingRegressor
from models.model import load_checkpoint, save_checkpoint
from utils.attention_viz import visualize_temporal_attention
from utils.heatmap_viz import visualize_heatmaps
from utils.patch_predictions_viz import visualize_patch_predictions
from utils.global_tokens import global_token_dir, precompute_global_tokens
from utils.teacher_heatmaps import precompute_teacher_heatmaps, teacher_grid_shape, teacher_heatmap_path
from utils.structure_metrics import evaluate_structure

DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"
RAW_DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "dataset"

ImageFile.LOAD_TRUNCATED_IMAGES = True


# HeatmapRegressor options for --train-teacher: the config of the teacher
# that worked (checkpoints/DV_20261027_201109_teacher) -- spread and smoothness
# keep its heatmap spatially rich, with no global token (it would flatten the
# map) and no teacher term of its own
TEACHER_CONFIG = dict(
    use_swin_transformer=False,  # 4-layer ViT (transformer_layers) on a 28x28 grid, like that teacher
    grid_size=28,
    spread_weight=0.1, # 0.1
    smooth_weight=0.2, # 0.2
    smooth_gamma=1.0,
    use_global_encoder_token=False,
    teacher_structural_weight=0.0,
    teacher_coarse_weight=0.0,
    teacher_mse_weight=0.0,
)


def build_model(args, history_len):
    """
    Supported models: any Hugging Face vision backbone, e.g.
    "google/vit-base-patch16-224-in21k", "facebook/convnext-tiny-224"

    Model-specific options are constructor parameters of each model class
    (HeatmapRegressor, SnowCoverageEmbeddingRegressor, SnowCoverageRegressor).
    """
    image_processor = AutoImageProcessor.from_pretrained(args.model)
    grid_kwargs = {}
    if args.grid_size is not None:
        grid_kwargs["grid_size"] = args.grid_size
    if getattr(args, "global_encoder_checkpoint", None):
        grid_kwargs["global_encoder_checkpoint"] = args.global_encoder_checkpoint
    if getattr(args, "init_from", None):
        # the backbone the --init-from checkpoint was saved with (same fallback as load_checkpoint)
        checkpoint = torch.load(Path(args.init_from) / "model.pt", map_location="cpu", weights_only=True)
        grid_kwargs["use_swin_transformer"] = checkpoint.get("use_swin_transformer", False)
    if args.train_teacher:
        model = HeatmapRegressor(**{**TEACHER_CONFIG, **grid_kwargs})
    elif args.use_heatmap_regressor:
        # precomputed global tokens: no need to keep the global encoder in memory
        model = HeatmapRegressor(load_global_encoder=not args.cache_global_tokens, **grid_kwargs)
    elif args.encoder_only:
        model = SnowCoverageEmbeddingRegressor(args.model)
    else:
        model = SnowCoverageRegressor(args.model, history_len)
    return model, image_processor


def run_epoch(model, loader, device, optimizer=None, debug=False):
    train = optimizer is not None
    model.train(train)
    total_loss, total_abs_err, n = 0.0, 0.0, 0

    with torch.set_grad_enabled(train):
        for pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels, *extras in tqdm(loader, leave=False):
            pixel_values = pixel_values.to(device)
            segmentation = segmentation.to(device)
            if segmentation_history is not None:
                segmentation_history = segmentation_history.to(device)
            history_pixel_values = history_pixel_values.to(device)
            timestamps = timestamps.to(device)
            labels = labels.to(device)
            # teacher heatmaps / global tokens, only when the dataset has them (HeatmapRegressor only)
            extra = {name: value.to(device) for name, value in extras[0].items()} if extras else {}
            loss, preds, *_ = model(
                pixel_values=pixel_values,
                history_pixel_values=history_pixel_values,
                timestamps=timestamps,
                segmentation=segmentation,
                segmentation_history=segmentation_history,
                labels=labels,
                debug=debug,
                **extra,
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

def teacher_mse_schedule(epoch, epochs, start, floor, hold_cosine=None):
    """--teacher-mse-decay's weight at `epoch` (1-based): `start` at the first
    epoch, `floor` at the last. Linear by default; with `hold_cosine` (a
    fraction of the epochs), held at `start` for that many epochs, then a
    cosine down to `floor`."""
    if hold_cosine is None:
        progress = (epoch - 1) / max(epochs - 1, 1)
        return floor + (start - floor) * (1 - progress)
    hold = round(hold_cosine * epochs)
    if epoch <= hold:
        return start
    progress = (epoch - hold) / max(epochs - hold, 1)
    return floor + (start - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def cached_global_token_dir(args, model, split):
    """The split's precomputed global token folder with --cache-global-tokens, else None."""
    if not (args.cache_global_tokens and getattr(model, "use_global_encoder_token", False)) or getattr(model, "oracle_global_token", False):
        return None
    return global_token_dir(model.global_encoder_checkpoint, split, args.mask_pixel_values_with_segmentation)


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
        teacher_structural_heatmap_dir=teacher_heatmap_path(args.teacher_structural, "train", "x").parent if args.teacher_structural else None,
        teacher_heatmap_dir=teacher_heatmap_path(args.teacher, "train", "x").parent if args.teacher else None,
        teacher_coarse_heatmap_dir=teacher_heatmap_path(args.teacher_coarse, "train", "x").parent if args.teacher_coarse else None,
        global_token_dir=cached_global_token_dir(args, model, "train"),
    )
    val_set = RoadSnowDataset(
        dataset_dir / "val", image_processor, args.history_dir, args.history_len,
        mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
        track_loaded_filenames=args.save_loaded_filenames,
        teacher_structural_heatmap_dir=teacher_heatmap_path(args.teacher_structural, "val", "x").parent if args.teacher_structural else None,
        teacher_heatmap_dir=teacher_heatmap_path(args.teacher, "val", "x").parent if args.teacher else None,
        teacher_coarse_heatmap_dir=teacher_heatmap_path(args.teacher_coarse, "val", "x").parent if args.teacher_coarse else None,
        global_token_dir=cached_global_token_dir(args, model, "val"),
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

    teacher_mse_start = getattr(model, "teacher_mse_weight", 0.0)
    for epoch in range(1, args.epochs + 1):
        if args.teacher_mse_decay:
            model.teacher_mse_weight = teacher_mse_schedule(epoch, args.epochs, teacher_mse_start, args.teacher_mse_floor,
                                                            args.teacher_mse_hold_cosine)
            print(f"epoch {epoch}: teacher_mse_weight={model.teacher_mse_weight:.3f}")
        train_loss, train_mae = run_epoch(model, train_loader, device, optimizer, debug=args.debug)
        if args.teacher_mse_decay:
            # without the decaying term, so val_loss (best checkpoint) stays comparable across epochs
            model.teacher_mse_weight = 0.0
        val_loss, val_mae = run_epoch(model, val_loader, device, debug=args.debug)
        if args.teacher_mse_decay:
            model.teacher_mse_weight = teacher_mse_start  # saved checkpoints keep the configured weight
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


def build_parser():
    """train.py's argument parser (also read by training_recipe.py for its defaults)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/vit-base-patch16-224-in21k", help="Hugging Face model checkpoint")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Directory containing train/val/test subfolders")
    parser.add_argument("--history-dir", default=str(RAW_DATASET_DIR), help="Directory of per-camera subfolders holding every raw frame, for historical context")
    parser.add_argument("--history-len", type=int, default=7, help="Number of past frames to feed the model alongside the current one")
    parser.add_argument("--output-dir", default="checkpoints", help="Where to save checkpoints (best, and per-epoch if --save-every-epoch)")
    parser.add_argument("--save-every-epoch", action="store_true", help="In addition to the best checkpoint, save one at the end of every epoch to <run_dir>/epoch_<N>")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true", help="Save a plot of the 10 history frames + current frame for every training sample fetched, to debug_samples/")
    parser.add_argument("--augment", action="store_true", help="Apply random data augmentation on the train split only: color jitter (per frame, RGB only), plus a horizontal flip and small rotation drawn once per sample and applied identically to pixel_values, history_pixel_values, segmentation, segmentation_history and the teacher heatmap")
    parser.add_argument("--save-loaded-filenames", action="store_true", help="Accumulate every image filename loaded (as a current or historical frame) for the train/val splits each epoch and for the test split after evaluation, writing each to <run_dir>/loaded_filenames_<split>.txt")
    parser.add_argument("--mask-pixel-values-with-segmentation", action="store_true", help="Zero out the parts of pixel_values and history_pixel_values that fall outside the segmentation mask before encoding")
    parser.add_argument("--encoder-only", type=str_to_bool, default=False, help="true/false: use the single-frame SnowCoverageEmbeddingRegressor instead of the temporal SnowCoverageRegressor")
    parser.add_argument("--use-heatmap-regressor", action="store_true", help="Use HeatmapRegressor (heatmap_model.py) instead, a model that predicts a dense per-pixel snow-level map, supervised by averaging it over the segmented (road) area only. Takes priority over --encoder-only. Its options are HeatmapRegressor's constructor parameters")
    parser.add_argument("--test-only-path", default=None)
    parser.add_argument("--teacher-mse-decay", action="store_true", help="Decay HeatmapRegressor's teacher_mse_weight (the --teacher term) linearly from its configured value at the first epoch to 0 at the last. val_loss is then computed without that term, so the best checkpoint is picked consistently")
    parser.add_argument("--teacher-mse-floor", type=float, default=0.0, help="With --teacher-mse-decay, the teacher_mse_weight reached at the last epoch (default 0)")
    parser.add_argument("--teacher-mse-hold-cosine", type=float, default=None, help="With --teacher-mse-decay: instead of a linear decay, hold teacher_mse_weight at its configured value for this fraction of the epochs (e.g. 0.25), then decay it to --teacher-mse-floor along a cosine")
    parser.add_argument("--teacher-trust-tau", type=float, default=None, help="Trust --teacher less on images where it's wrong: scales each image's teacher_mse term by exp(-|teacher road average - label| / tau), tau in snow-level units (e.g. 2). Default: all images weighted equally")
    parser.add_argument("--init-from", default=None, help="HeatmapRegressor checkpoint dir to initialize the model's weights from before training (same architecture required; only the weights, not the optimizer)")
    parser.add_argument("--grid-size", type=int, default=None, help="HeatmapRegressor's logit grid size (default: the model's own default). Must divide 224 (and be 56 with the pretrained Swin backbone)")
    parser.add_argument("--global-encoder-checkpoint", 
                        default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/pipeline_20261208_191157/global_regressor/20261208_191202/best", help="HeatmapRegressor's frozen global predictor checkpoint dir, used for its global conditioning token (default: HeatmapRegressor's own global_encoder_checkpoint default)")
    parser.add_argument("--teacher-structural",
                        default=None, 
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20261027_201109_teacher/best", #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/20261031_164846/best",
                        help="Path to a teacher HeatmapRegressor checkpoint dir (e.g. checkpoints/DV_20261027_201109_teacher/best). When set, its heatmaps for every train/val/test image are precomputed to <teacher>/teacher_heatmaps/<split>/ (already-saved ones are skipped)")
    parser.add_argument("--teacher-coarse", 
                        default=None,
                        help="Path to a second teacher HeatmapRegressor checkpoint dir, used instead of --teacher-structural by the cell consistency term (HeatmapRegressor's teacher_coarse_weight), e.g. a teacher trained on a coarse grid. Its heatmaps are precomputed like --teacher-structural's. Works with --train-teacher too")
    parser.add_argument("--teacher",
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/recipe_20261110_191623/grid_224/20261110_203700/best",
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/recipe_20261108_163154/grid_224/20261108_175125/best",
                        default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/pipeline_20261208_191157/recipe_20261208_195219/grid_224/20261208_211307/best",
                        #default="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/recipe_20261106_130727/grid_224/20261106_142900/best",
                        help="Path to a third teacher HeatmapRegressor checkpoint dir, on the same grid as the model being trained: adds an MSE between the two heatmaps' road averages in each grid cell (like --teacher-coarse's term, but on the student's own grid), weighted by HeatmapRegressor's teacher_mse_weight. Its heatmaps are precomputed like --teacher-structural's. Works with --train-teacher too")
    parser.add_argument("--cache-global-tokens", type=str_to_bool, default=None, help="true/false (default: true, false with --train-teacher): with HeatmapRegressor's use_global_encoder_token, precompute the frozen global encoder's token for every train/val/test image to <global_encoder_checkpoint>/global_tokens[_masked]/<split>/ (already-saved ones are skipped) and load them instead of running the encoder every step. Cached tokens come from the unaugmented image")
    parser.add_argument("--train-teacher", action="store_true", help="Train a teacher HeatmapRegressor (for --teacher-structural in later runs) with TEACHER_CONFIG's options instead of HeatmapRegressor's defaults. Implies --use-heatmap-regressor and ignores --teacher-structural")
    return parser


def main():
    args = build_parser().parse_args()

    if args.train_teacher:
        args.use_heatmap_regressor = True
        args.teacher_structural = None
    cache_global_tokens_explicit = args.cache_global_tokens is not None
    if not cache_global_tokens_explicit:
        args.cache_global_tokens = not args.train_teacher

    if args.encoder_only:
        args.batch_size = 16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    for teacher_path in (args.teacher_structural, args.teacher_coarse, args.teacher):
        if teacher_path:
            precompute_teacher_heatmaps(
                teacher_path, args.dataset_dir, device,
                batch_size=args.batch_size, num_workers=args.num_workers,
                mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
            )

    if args.test_only_path and args.use_heatmap_regressor:
        # the tested checkpoint's own model (all its saved options), not one built
        # from heatmap_model.py's current defaults, which may not even be buildable
        model, image_processor = load_heatmap_checkpoint(Path(args.test_only_path), device)
    else:
        model, image_processor = build_model(args, args.history_len)
    if args.init_from:
        # e.g. a teacher with the same architecture (recipe_final_student.py)
        state_dict = torch.load(Path(args.init_from) / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        missing = [k for k in missing if not k.startswith(("global_encoder.", "excel.encoder."))]  # never saved in checkpoints
        # an oracle_global_token student from a non-oracle checkpoint: its oracle MLP (and the
        # conditioning token's projection, if that checkpoint had none) start fresh
        # (as does the ExCEL upsampler, from a checkpoint trained without it)
        fresh = [k for k in missing if k.startswith(("oracle_mlp.", "patch_transformer.cond_", "excel_cond_proj.", "excel_upsampler.", "excel_cam_calib."))]
        missing = [k for k in missing if k not in fresh]
        if fresh:
            print(f"--init-from: {len(fresh)} oracle/conditioning/upsampler parameters not in the checkpoint keep their fresh init")
        if missing or unexpected:
            raise RuntimeError(f"--init-from {args.init_from} doesn't match the model: missing {missing}, unexpected {unexpected}")
        print(f"initialized the model from {args.init_from}")
    model.to(device)
    # the cell consistency term uses --teacher-coarse when set, otherwise --teacher-structural
    coarse_uses_structural = getattr(model, "teacher_coarse_weight", 0) > 0 and not args.teacher_coarse
    if args.teacher_structural and getattr(model, "teacher_structural_weight", 0) == 0 and not coarse_uses_structural:
        print("warning: --teacher-structural is set but the model's teacher_structural_weight is 0 (and the cell consistency term doesn't use it), so its heatmaps are loaded but unused")
    if args.teacher_coarse and getattr(model, "teacher_coarse_weight", 0) == 0:
        print("warning: --teacher-coarse is set but the model's teacher_coarse_weight is 0, so its heatmaps are loaded but unused")
    if args.teacher_structural and hasattr(model, "teacher_structural_grid_shape"):
        # teacher_structural_loss_on_grid then compares at the coarser of the two grids
        model.teacher_structural_grid_shape = teacher_grid_shape(args.teacher_structural)
    if args.teacher_coarse and hasattr(model, "teacher_coarse_grid_shape"):
        model.teacher_coarse_grid_shape = teacher_grid_shape(args.teacher_coarse)
    if args.teacher and getattr(model, "teacher_mse_weight", 0) == 0:
        print("warning: --teacher is set but the model's teacher_mse_weight is 0, so its heatmaps are loaded but unused")
    if args.teacher_trust_tau is not None:
        model.teacher_trust_tau = args.teacher_trust_tau
    if args.teacher and hasattr(model, "teacher_grid_shape"):
        # the model warns if it differs from its own grid
        model.teacher_grid_shape = teacher_grid_shape(args.teacher)
    if getattr(model, "oracle_global_token", False):
        print("oracle_global_token: the model is conditioned on an MLP of the ground-truth snow level (upper bound, not a deployable model)")
    if args.cache_global_tokens and not getattr(model, "oracle_global_token", False):
        if not getattr(model, "use_global_encoder_token", False):
            if cache_global_tokens_explicit:
                print("warning: --cache-global-tokens is set but the model doesn't use a global encoder token; ignoring it")
        else:
            if args.augment:
                print("warning: --cache-global-tokens with --augment: the cached global tokens come from the unaugmented images")
            # loaded only for the precompute (the model itself doesn't keep it)
            global_encoder = load_global_encoder_model(model.global_encoder_checkpoint, device)
            precompute_global_tokens(
                global_encoder, image_processor, model.global_encoder_checkpoint, args.dataset_dir, device,
                batch_size=args.batch_size, num_workers=args.num_workers,
                mask_pixel_values_with_segmentation=args.mask_pixel_values_with_segmentation,
            )
            del global_encoder
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.test_only_path:
        if args.use_heatmap_regressor:
            best_model = model  # already loaded from the checkpoint above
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
        global_token_dir=cached_global_token_dir(args, best_model, "test"),
    )
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch)
    test_loss, test_mae = run_epoch(best_model, test_loader, device, debug=args.debug)
    if args.save_loaded_filenames:
        test_set.save_loaded_filenames(run_dir, "test")
    print(f"test_loss={test_loss:.4f} test_mae={test_mae:.4f}")
    if args.use_heatmap_regressor:
        # does the heatmap follow the image's structure? (proxies, see utils/structure_metrics.py)
        structure = evaluate_structure(best_model, test_loader, device, image_processor.image_mean, image_processor.image_std,
                                       out_path=run_dir / "structure_metrics_test.csv", paths=test_set.paths)
        print(f"test_image_correlation={structure['image_correlation']:.4f} (n={structure['n_correlation']}) "
              f"test_edge_alignment={structure['edge_alignment']:.4f} (n={structure['n_alignment']}) "
              f"test_heatmap_std={structure['heat_std']:.4f} "
              f"test_amplitude={structure['amplitude']:.4f} "
              f"test_weighted_correlation={structure['weighted_correlation']:.4f} "
              f"test_weighted_alignment={structure['weighted_alignment']:.4f} "
              f"of {structure['n_images']} images, skipped: {structure['skipped']}")

    # next to the run's best/ (or in the --test-only-path checkpoint): one file per trained component
    results = {"checkpoint": str(run_dir / "best") if not args.test_only_path else str(run_dir),
               "test_loss": test_loss, "test_mae": test_mae}
    if args.use_heatmap_regressor:
        results["structure"] = structure
    (run_dir / "test_results.json").write_text(json.dumps(
        results, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)))
    print(f"test results saved to {run_dir / 'test_results.json'}")

    #if args.debug and args.test_only_path:
    #    visualize_temporal_attention(
    #        best_model, test_set, device, run_dir,
    #        add_segmentation_to_sequence=best_model.add_segmentation_to_sequence,
    #        add_segmentation_history_to_sequence=best_model.add_segmentation_history_to_sequence,
    #        segmentation_history_downsample_ratio=best_model.segmentation_history_downsample_ratio,
    #        skip_history_pixel_values=best_model.skip_history_pixel_values,
    #    )

    if args.debug and args.test_only_path and getattr(best_model, "use_patch_regressor", False) and not args.use_heatmap_regressor:
        visualize_patch_predictions(best_model, test_set, device, run_dir)

    if args.debug and args.test_only_path and args.use_heatmap_regressor:
        visualize_heatmaps(best_model, test_set, device, run_dir)


if __name__ == "__main__":
    main()

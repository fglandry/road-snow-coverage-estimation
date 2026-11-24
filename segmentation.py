"""Run semantic segmentation over every raw image of every camera referenced
in dataset/stratified, and save the result.

Segments each image under `dataset/dataset/<camera>/*.jpeg` -- for every
`<camera>` (`cam_<id>`, no timestamp) that appears in any of
dataset/stratified's train/val/test splits -- keeps only the "road" class,
and writes two PNGs per image under `dataset/segmented/<camera>/`, mirroring
the input's directory structure:
  - `<stem>.png`       -- binary road mask (255 = road, 0 = everything else)
  - `<stem>_color.png` -- RGB visualization (road in a fixed color, black elsewhere)

Already-segmented images are skipped, so the script can be interrupted and
re-run to resume.

Two model architectures are supported via --model-type:
  - firefly (default): Firefly-RGB, DINOv3 ViT-B/16 backbone (see
    firefly_model.py). Requires a local clone of the DINOv3 backbone code
    (see --dinov3-repo-dir):
        git clone https://github.com/facebookresearch/dinov3.git
    Licensing: Firefly-RGB is CC BY-NC-SA 4.0 (non-commercial, share-alike);
    the DINOv3 backbone code is under Meta's own DINOv3 License. Both apply.
  - segformer: a stock transformers SegFormer checkpoint (safetensors, no
    extra setup, e.g. chribark/segformer-b3-finetuned-UAVid).
"""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFile
from safetensors.torch import load_file
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
from tqdm import tqdm

from dataset import parse_camera_and_timestamp
from models.firefly_model import FireflyConfigRGB, FireflyForSemanticSegmentationRGB

from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

RAW_DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "dataset"
SEGMENTED_DIR = Path(__file__).resolve().parent / "dataset" / "segmented"
STRATIFIED_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"
DINOV3_REPO_DIR = Path(__file__).resolve().parent / "dinov3"

ImageFile.LOAD_TRUNCATED_IMAGES = True

FIREFLY_CHECKPOINT_SUBFOLDER = "Firefly_RGB"
DEFAULT_FIREFLY_MODEL = "markus-42/SegFly-Firefly"
DEFAULT_SEGFORMER_MODEL = "chribark/segformer-b3-finetuned-UAVid"
ROAD_COLOR = np.array([128, 64, 128], dtype=np.uint8)


def load_firefly_model(model_name, dinov3_repo_dir):
    """Build a Firefly-RGB model (DINOv3 ViT-B/16 backbone + MLP head) and
    load the checkpoint's weights. Returns (model, image_processor, road_class_id)."""
    if not Path(dinov3_repo_dir).is_dir():
        raise FileNotFoundError(
            f"DINOv3 repo not found at {dinov3_repo_dir}. Clone it first: "
            f"git clone https://github.com/facebookresearch/dinov3.git {dinov3_repo_dir}"
        )

    config_path = hf_hub_download(model_name, f"{FIREFLY_CHECKPOINT_SUBFOLDER}/config.json")
    with open(config_path) as f:
        raw_config = json.load(f)
    road_class_id = int(raw_config["label2id"]["road"])

    config = FireflyConfigRGB(
        num_labels=raw_config["num_labels"],
        image_size=raw_config["image_size"],
        embedding_dim=raw_config["embedding_dim"],
        backbone_embed_dim=raw_config["backbone_embed_dim"],
        patch_size=raw_config["patch_size"],
        repo_dir=str(dinov3_repo_dir),
        model_name=raw_config["backbone"],
        semantic_loss_ignore_index=raw_config["semantic_loss_ignore_index"],
    )
    model = FireflyForSemanticSegmentationRGB(config)

    weights_path = hf_hub_download(model_name, f"{FIREFLY_CHECKPOINT_SUBFOLDER}/model.safetensors")
    state_dict = load_file(weights_path)
    state_dict = {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)

    image_processor = AutoImageProcessor.from_pretrained(model_name, subfolder=FIREFLY_CHECKPOINT_SUBFOLDER)
    return model, image_processor, road_class_id


def load_segformer_model(model_name):
    """Build a stock transformers SegFormer semantic segmentation model --
    unlike Firefly, no vendored code or external repo needed, just
    AutoModelForSemanticSegmentation. Returns (model, image_processor, road_class_id)."""
    model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    road_class_id = model.config.label2id["road"]
    return model, image_processor, road_class_id


def find_stratified_frames(stratified_dir):
    """(camera, timestamp) for every image under `stratified_dir`'s split subfolders."""
    frames = set()
    for split_dir in Path(stratified_dir).iterdir():
        if not split_dir.is_dir():
            continue
        for path in split_dir.iterdir():
            if not path.is_file():
                continue
            try:
                frames.add(parse_camera_and_timestamp(path.name))
            except ValueError:
                continue
    return frames


def find_cameras(stratified_dir):
    """Unique camera names (`cam_<id>`, no timestamp) referenced by any image
    under `stratified_dir`'s split subfolders."""
    return {camera for camera, _ in find_stratified_frames(stratified_dir)}


EASTERN_UTC_OFFSET = timezone(timedelta(hours=-5))  # dataset timestamps are all January (EST, no DST)


def is_daytime(timestamp, start_hour=8, end_hour=16):
    """Whether `timestamp` (unix epoch seconds) falls within [start_hour, end_hour)
    local time, safely inside actual daylight hours for this dataset's location
    and season (sunrise/sunset are roughly 7:30/16:30 EST in January)."""
    local_dt = datetime.fromtimestamp(timestamp, tz=EASTERN_UTC_OFFSET)
    return start_hour <= local_dt.hour < end_hour


def read_frames_file(path):
    """(camera, timestamp) for every filename listed in the text file at
    `path` (one per line, as written by train.py's --save-loaded-filenames),
    identifying frames by camera/timestamp rather than exact filename since
    the same frame can appear under different filenames (e.g. a labeled
    `<label>_cam_<id>_<timestamp>.jpg` in a stratified split vs. the raw
    `cam_<id>_<timestamp>.jpg` this script reads from --input-dir)."""
    frames = set()
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            frames.add(parse_camera_and_timestamp(line))
        except ValueError:
            continue
    return frames


def find_images(input_dir, cameras, one_per_camera=False, daytime_only=False, stratified_frames=None, allowed_frames=None):
    needs_parse = daytime_only or stratified_frames is not None or allowed_frames is not None
    for camera in sorted(cameras):
        camera_dir = Path(input_dir) / camera
        if not camera_dir.is_dir():
            print(f"  warning: no raw images found for camera {camera} under {input_dir}")
            continue
        for path in sorted(camera_dir.iterdir()):
            if not (path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")):
                continue
            if needs_parse:
                try:
                    frame = parse_camera_and_timestamp(path.name)
                except ValueError:
                    continue
                if stratified_frames is not None and frame not in stratified_frames:
                    continue
                if allowed_frames is not None and frame not in allowed_frames:
                    continue
                if daytime_only and not is_daytime(frame[1]):
                    continue
            yield path
            if one_per_camera:
                break


def segment(model, image_processor, image, device, road_class_id):
    """Returns a binary road mask (uint8, 1 = road, 0 = everything else) at
    the input image's resolution.

    The image is padded to a square before resizing (rather than resizing
    directly, which would stretch a non-square source image and distort the
    scene) -- this measurably improved road coverage in testing."""
    width, height = image.size
    side = max(width, height)
    pad_left, pad_top = (side - width) // 2, (side - height) // 2
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(image, (pad_left, pad_top))

    inputs = image_processor(images=square, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(inputs.pixel_values).logits

    upsampled = torch.nn.functional.interpolate(logits.float(), size=(side, side), mode="bilinear", align_corners=False)
    class_map_square = upsampled.argmax(dim=1)[0].cpu().numpy()
    class_map = class_map_square[pad_top : pad_top + height, pad_left : pad_left + width]
    return (class_map == road_class_id).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", choices=["firefly", "segformer"], default="firefly", help="Which architecture to load: firefly (DINOv3-backed, needs --dinov3-repo-dir) or segformer (stock transformers checkpoint, no extra setup)")
    parser.add_argument("--model", default=None, help="Hugging Face repo to load; defaults to a known-good checkpoint for the chosen --model-type")
    parser.add_argument("--dinov3-repo-dir", default=str(DINOV3_REPO_DIR), help="Local clone of https://github.com/facebookresearch/dinov3 (backbone architecture code, --model-type firefly only)")
    parser.add_argument("--input-dir", default=str(RAW_DATASET_DIR), help="Root directory of per-camera subfolders to segment")
    parser.add_argument("--output-dir", default=str(SEGMENTED_DIR), help="Where to mirror the input structure with segmentation results")
    parser.add_argument("--stratified-dir", default=str(STRATIFIED_DIR), help="Only segment cameras referenced under this directory's train/val/test splits")
    parser.add_argument("--limit", type=int, default=None, help="Only process this many images (for a quick test run)")
    parser.add_argument("--debug", action="store_true", help="Only process one image per camera, and also save the original RGB image alongside the mask/color outputs")
    parser.add_argument("--stratified-only", action="store_true", help="Only segment raw images that are actually referenced under --stratified-dir (i.e. the labeled train/val/test images), instead of every raw frame for those cameras")
    parser.add_argument("--filenames-file", default=None, help="Only segment raw images whose camera/timestamp matches a filename listed in this text file (one filename per line, e.g. checkpoints/<run>/loaded_filenames.txt from train.py's --save-loaded-filenames)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cameras = find_cameras(args.stratified_dir)
    print(f"Found {len(cameras)} cameras under {args.stratified_dir}")

    if args.model_type == "firefly":
        model_name = args.model or DEFAULT_FIREFLY_MODEL
        model, image_processor, road_class_id = load_firefly_model(model_name, args.dinov3_repo_dir)
    else:
        model_name = args.model or DEFAULT_SEGFORMER_MODEL
        model, image_processor, road_class_id = load_segformer_model(model_name)
    model = model.to(device).eval()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    stratified_frames = find_stratified_frames(args.stratified_dir) if args.stratified_only else None
    allowed_frames = None
    if args.filenames_file:
        allowed_frames = read_frames_file(args.filenames_file)
        print(f"Restricting to {len(allowed_frames)} frames listed in {args.filenames_file}")
    paths = list(find_images(input_dir, cameras, one_per_camera=args.debug, daytime_only=args.debug, stratified_frames=stratified_frames, allowed_frames=allowed_frames))
    if args.limit:
        paths = paths[: args.limit]

    processed = skipped = failed = 0
    for path in tqdm(paths):
        relative = path.relative_to(input_dir)
        mask_path = (output_dir / relative).with_suffix(".png")
        #color_path = mask_path.with_name(mask_path.stem + "_color.png")
        rgb_path = mask_path.with_name(mask_path.stem + "_rgb.png")

        if mask_path.exists() and (not args.debug or rgb_path.exists()):
            skipped += 1
            continue

        try:
            image = Image.open(path).convert("RGB")
            road_mask = segment(model, image_processor, image, device, road_class_id)
        except Exception as e:
            print(f"  skipping unreadable image {path}: {e}")
            failed += 1
            continue

        mask_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(road_mask * 255, mode="L").save(mask_path)
        #color = np.zeros((*road_mask.shape, 3), dtype=np.uint8)
        #color[road_mask == 1] = ROAD_COLOR
        #Image.fromarray(color).save(color_path)
        if args.debug:
            image.save(rgb_path)
        processed += 1

    print(f"done: {processed} segmented, {skipped} already done, {failed} failed")


if __name__ == "__main__":
    main()

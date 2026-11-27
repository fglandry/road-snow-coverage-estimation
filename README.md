# road-snow-coverage-estimation

Estimates how much snow covers the road in road-camera images. The heatmap model
([models/heatmap_model.py](models/heatmap_model.py)) predicts a per-pixel snow-level map (0–10). Its score
for an image is the average of that map over the segmented road area.

By default the heatmap model uses a vision transformer, `PatchTokenTransformer`:
- it splits the 224×224 input into a 56×56 grid of 4×4-pixel patch tokens
- a 4-layer transformer encoder (d_model 256, 8 heads) processes the tokens
- **tokens outside the road mask are left out of attention (`mask_non_road_tokens=True`,
  the default), so road tokens only attend to other road tokens**
- the transformer is trained from scratch
- each layer's output is combined by a learned per-pixel gate (`ViTLayerFusion`) and
  projected to one snow logit per patch
- the patch logits are upsampled to the full image size

## Requirements

Python 3.10+ with a CUDA GPU recommended.

```bash
pip install torch torchvision transformers huggingface_hub safetensors \
            numpy pillow matplotlib tqdm scikit-learn boto3
```

## 1. Prepare the dataset

Every script expects this layout under `dataset/`:

```
dataset/
├── stratified/            # labeled images, split into train/val/test
│   ├── train/  <label>_cam_<id>_<timestamp>.jpeg
│   ├── val/
│   └── test/
├── dataset/               # every raw frame, one folder per camera (history frames)
│   └── cam_<id>/cam_<id>_<timestamp>.jpeg
└── segmented/             # road masks, one folder per camera
    └── cam_<id>/cam_<id>_<timestamp>.png
```

The leading number in each labeled filename (for example `3_cam_600014-0-0--1_1642946415.jpeg`)
is the snow coverage score the model learns to predict.

**a. Labeled splits.** Unzip the provided archive into `dataset/stratified/`:

```bash
mkdir -p dataset/stratified
unzip dataset/snow-coverage-dataset.zip -d dataset/stratified
```

To build new splits from a flat folder of labeled images instead (70/15/15, stratified by
label), see [utils/divide_dataset.py](utils/divide_dataset.py).

**b. Raw frames.** Download every frame for the labeled cameras from the
`road-cameras-dataset` S3 bucket into `dataset/dataset/`. You need AWS credentials, set up
with `aws configure` or passed with `--profile`. The script gets the camera list from
`dataset/annotated/`:

```bash
python utils/pull_imgs_from_remote.py
```

**c. Road segmentation masks.** Each sample needs a road mask in `dataset/segmented/`; the
loader raises an error when one is missing. The default Firefly model needs a local DINOv3
clone:

```bash
git clone https://github.com/facebookresearch/dinov3.git models/dinov3
python segmentation.py                       # Firefly (DINOv3), the default
# or: python segmentation.py --model-type segformer   (no DINOv3 needed)
```

Images that are already segmented are skipped, so the script can be stopped and run again.
Add `--stratified-only` to segment only the labeled images. History frames also need masks,
so leave that flag off for a full run.

## 2. Train the heatmap model

```bash
python train.py --use-heatmap-regressor \
                --epochs 100 --batch-size 2 --lr 5e-5 --augment
```

- By default the model gets plain RGB. Set `use_segmentation_channel=True` in
  `HeatmapRegressor` (`models/heatmap_model.py`) to also feed the road mask as a 4th input
  channel, or add `--mask-pixel-values-with-segmentation` to set the pixels outside the road
  to zero.
- Model options are constructor parameters of `HeatmapRegressor`, not command-line flags.
- Checkpoints go to `checkpoints/<YYYYmmdd_HHMMSS>/best/`. Add `--save-every-epoch` to also
  keep one checkpoint per epoch.
- When training ends, the best checkpoint is evaluated on the test split automatically.

## 3. Test the heatmap model from pretrained weights

Point `--test-only-path` at a checkpoint folder that contains `model.pt` and
`preprocessor_config.json`:

```bash
python train.py --use-heatmap-regressor \
                --test-only-path checkpoints/20260919_100645/best
```

This prints `test_loss` (MSE) and `test_mae` on `dataset/stratified/test`. Add `--debug` to
also save heatmap visualizations to `<checkpoint>/heatmaps/`.

The model options (input channels, transformer type, etc.) are stored in the checkpoint, so
the model is rebuilt the way it was trained.

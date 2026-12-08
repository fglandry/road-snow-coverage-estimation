# Weakly Supervised Recursive Self-Distillation for Dense Spatial Estimation of Road Snow Coverage

Knowing where snow lies on the road, and not only how much, is useful for autonomous vehicle perception and motion planning, and for planning road maintenance. Dense snow annotations are costly and noisy, and existing datasets only label each image with its overall snow coverage.

This repository learns **dense road snow coverage maps from image-level labels only**, with a recursive self-distillation pipeline in three stages:

1. **Structural teacher**: learns how snow is spatially distributed on the road.
2. **Coarse-to-fine self-distillation**: raises the map resolution step by step
   (7×7 → 224×224) while keeping the spatial structure.
3. **Final distillation**: improves the calibration of the final student.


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

## 2. Running the pipeline end-to-end

```bash
python recipe_pipeline.py
```

This runs every stage in order, each one feeding the next:

1. Global regressor (single-frame ViT), used to condition the students
2. Structural teacher
3. Coarse-to-fine students (`recipe_coarse_to_fine.py`)
4. Final student (`recipe_final_student.py`)

- To skip a stage, give an existing checkpoint with `--global-regressor`,
  `--teacher-structural` or `--c2f-student` (or set it as that argument's default in
  `recipe_pipeline.py`).
- `--epochs N` sets the number of epochs for every stage. Other arguments are passed on to
  every `train.py` run. Stage-specific ones go in `--global-args`, `--teacher-args`,
  `--c2f-args` or `--final-args`, e.g. `--final-args "--teacher-mse-floor 0.1"`.
- Everything is saved under `checkpoints/pipeline_<YYYYmmdd_HHMMSS>/`. `pipeline.json` lists
  each stage's checkpoint and is updated after every stage.
- When each training run ends, its best checkpoint is evaluated on the test split
  automatically.

## 3. Testing the distilled model (or loading from pretrained weights)

Point `--test-only-path` at the final student's checkpoint folder (it contains `model.pt`
and `preprocessor_config.json`). After a pipeline run, its path is the `final_student`
entry of `pipeline.json`:

```bash
python train.py --use-heatmap-regressor \
                --test-only-path checkpoints/pipeline_<YYYYmmdd_HHMMSS>/final_student_<YYYYmmdd_HHMMSS>/iter_1/<YYYYmmdd_HHMMSS>/best
```

This evaluates the model on `dataset/stratified/test` and prints:

- `test_loss` (MSE) and `test_mae` against the image-level labels
- the structural metrics: image correlation, edge alignment and normalized spread
  (`test_amplitude`), also saved per image to `<checkpoint>/structure_metrics_test.csv`

Add `--debug` to also save, for every test image, the image next to its predicted coverage
map (0–100%) to `<checkpoint>/heatmaps/`.

The model options (backbone, grid size, global regressor, etc.) are stored in the
checkpoint, so the model is rebuilt the way it was trained. The global regressor it was
trained with must still be at the path saved in the checkpoint.

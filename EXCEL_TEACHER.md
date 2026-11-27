# ExCEL as structural teacher

Goal: replace the trained ViT structural teacher with training-free CLIP snow maps
(ExCEL), keeping everything else fixed (global encoder, student, losses), and see
whether the student's heatmaps follow the snow better. Judged on structure metrics
(image_correlation, edge_alignment), not MAE.

## How the maps are made

- Script: `ExCEL/tools/snow_cam.py` (ExCEL repo, `excel` env), with the text descriptors
  `ExCEL/attributes_text/descriptors_snow_bare_road.json` (40 "snow on the road" + 40
  "bare road" descriptions: wet asphalt, salt, lane paint...).
- Per patch: p(snow) = softmax(100 * cos(patch, [snow text, bare-road text])), with ExCEL's
  text-semantic enrichment (TSE; `--no-tse` for the ablation). No per-image rescaling, so
  the road average is a snow amount. The `par` variant is smoothed along image edges with
  ExCEL's PAR.
- No label is used: the same map can be produced at test time.
- `--size 320` gives a 20x20 patch grid, `--size 448` a 28x28 grid (same as the ViT teacher).
- Saved directly in the teacher format (no change to train.py):
  `<out>/{par,nopar}/teacher_heatmaps/<split>/<stem>.pt`, float16, 224x224, 0-10,
  plus `config.json` with `grid_shape`.

Copies of both files are in `excel/` of this repo. The script imports ExCEL's own code
(its CLIP, TSE and PAR), so to run it, put `snow_cam.py` in `ExCEL/tools/` and the JSON in
`ExCEL/attributes_text/` of a clone of https://github.com/zwyang6/ExCEL.

Generate (from the ExCEL root, excel env):

    python tools/snow_cam.py --size 448 --data-dir ../road-snow-coverage-estimation/dataset/stratified \
        --mask-dir ../road-snow-coverage-estimation/dataset/segmented \
        --out-dir ../road-snow-coverage-estimation/checkpoints/excel_tse_448

Zero-shot (road average x10 vs label, all splits, 448): Spearman 0.53 (nopar) / 0.55 (par),
MAE 2.38 / 2.93. Biased up and compressed: bare roads read ~4, fully snowy ~7. This does not
matter for the teacher: `centered_mse` removes each map's own road mean.

## Setup

- Dataset: `dataset/stratified` after merging 28 duplicate frames and removing 6 corrupt
  images: 1,295 images (train 903 / val 195 / test 197).
- Global encoder: `--encoder-only`, test MAE 0.78.
- Student: HeatmapRegressor defaults (Swin-style, 224x224 token grid, conditioned on the
  global encoder's token).
- New train.py flags (pass HeatmapRegressor options without editing its defaults):
  `--global-encoder-checkpoint`, `--teacher-structural-loss`, `--spread-weight`, `--smooth-weight`.

Training command (runs C, C-448, B; only `--teacher-structural` changes):

    python train.py --use-heatmap-regressor --epochs 60 --augment --history-len 0 \
      --global-encoder-checkpoint <encoder>/best --teacher "" \
      --teacher-structural checkpoints/excel_tse_448/par --teacher-structural-loss centered_mse \
      --spread-weight 0.1 --smooth-weight 0.2

## Results (test set, 197 images, one seed per run)

### Teachers (the maps themselves, `score_teacher_maps.py` / `--test-only-path`)

| Teacher                | Grid  | MAE  | image_corr | edge_align | amplitude |
|------------------------|-------|------|------------|------------|-----------|
| ViT (trained)          | 28x28 | 0.89 | **0.450**  | 0.403      | **0.426** |
| ExCEL par, 448         | 28x28 | 2.96 | 0.278      | **0.516**  | 0.346     |
| ExCEL par, 320         | 20x20 | 3.08 | 0.200      | 0.461      | 0.297     |
| ExCEL nopar, 448       | 28x28 | 2.39 | 0.227      | 0.215      | 0.512     |

### Students

| Run   | Teacher           | Loss / extras                       | MAE   | image_corr | edge_align | amplitude | w_corr | w_align |
|-------|-------------------|-------------------------------------|-------|------------|------------|-----------|--------|---------|
| 2     | none              | -                                   | 0.805 | 0.253      | 0.707      | 0.015     | 0.004  | -       |
| 3     | ExCEL par 20x20   | correlation                         | 0.790 | 0.319      | 0.590      | 0.068     | 0.023  | -       |
| A     | ExCEL par 20x20   | centered_mse                        | 0.818 | 0.467      | 0.653      | 0.232     | 0.119  | 0.154   |
| C     | ExCEL par 20x20   | centered_mse + spread + smooth (60 ep) | 0.857 | **0.544** | **0.695** | 0.268 | 0.146 | 0.186 |
| C-448 | ExCEL par 28x28   | same as C                           | 0.847 | 0.501      | 0.645      | **0.317** | **0.161** | **0.201** |
| B     | ViT 28x28         | same as C                           | 0.838 | **0.601**  | 0.524      | **0.367** | **0.240** | 0.194 |
| N     | none              | spread + smooth (60 ep)             | 0.835 | 0.199      | 0.604      | 0.047     | 0.013  | 0.027   |

Runs 2, 3 and A: 100 epochs, no spread or smoothness. C, C-448, B and N share all settings
except the teacher, so they compare directly; C-448 vs B is the ExCEL-vs-ViT test.

Reading so far:
- `correlation` transfers the teacher's pattern but not its strength (run 3: flat maps);
  `centered_mse` transfers contrast too (run A).
- Spread + smoothness improve every structure metric (C vs A); part of the edge_align gain
  comes from the smoothness loss, which favours that metric.
- The 28x28 ExCEL teacher gives more contrast, slightly lower raw correlations (C-448 vs C).

## Evaluation scripts

- `score_teacher_maps.py <teacher dirs>`: MAE + structure metrics of saved teacher maps,
  using train.py's own `evaluate_structure`.
- `evaluate_report.py --run NAME=<ckpt or stats.csv:column> ...`: MAE, Spearman, accuracy,
  ±1 accuracy, macro accuracy, confusion matrix; on all test images, the 23 from cameras
  unseen in train, and per network.

## Caveats

- One seed per run: MAE differences of a few hundredths are noise.
- Structure metrics are computed on each model's own grid: compare teachers with teachers
  and students with students only.
- Road masks are wrong on about a third of the snowy scenes (road missed, snow fields or
  trucks included); all runs see the same masks.

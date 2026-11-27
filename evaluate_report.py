"""One evaluation for every run (test split): MAE, Spearman, accuracy, +-1 accuracy, macro
accuracy and an 11x11 confusion matrix, on all test images, on the unseen-camera images
(camera absent from train) and per network (camera suffix --1, --4, ...). For heatmap
students, also the mean structure metrics (image_correlation, edge_alignment, heat_std,
amplitude) from train.py's structure_metrics_test.csv, over the same subsets.

Accuracy / confusion matrix: prediction clipped to [0, 10], prediction AND label rounded
half up to the nearest integer (merged duplicates have fractional labels, e.g. 1.33).
Macro accuracy: mean over label classes present of the per-class accuracy. MAE and
Spearman use the unrounded values.

Each --run is NAME=SOURCE, where SOURCE is
  - a HeatmapRegressor checkpoint dir (with model.pt): run on the test split; predictions
    cached to <ckpt>/predictions_test.csv (--recompute to redo)
  - CSV:COLUMN, a CSV with a `file` column (image filename), e.g. ExCEL's stats.csv:par
    (zero-shot road mean x10; only its test rows are used)

Outputs <out-dir>/summary.csv and, per run, <out-dir>/<NAME>/{predictions,confusion}.csv
and confusion.png.

Run from the repo root (snow env), e.g.:
    python evaluate_report.py --out-dir reports/eval \
        --run no_teacher=checkpoints/20261113_230818/best \
        --run excel_corr=checkpoints/20261113_230852/best \
        --run excel_zeroshot_par=checkpoints/excel_tse/stats.csv:par \
        --run excel_zeroshot_nopar=checkpoints/excel_tse/stats.csv:nopar
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import ImageFile
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RoadSnowDataset, collate_batch
from models.heatmap_model import load_checkpoint as load_heatmap_checkpoint
from utils.global_tokens import global_token_dir

ImageFile.LOAD_TRUNCATED_IMAGES = True
DATASET_DIR = Path(__file__).resolve().parent / "dataset" / "stratified"
CLASSES = np.arange(11)
STRUCTURE = ("image_correlation", "edge_alignment", "heat_std", "amplitude")


def camera_of(filename):
    stem = Path(filename).stem
    return stem[stem.index("cam"):].rsplit("_", 1)[0]


def round_half_up(x):
    return np.floor(np.asarray(x, dtype=float) + 0.5).astype(int)


def heatmap_predictions(ckpt, dataset_dir, device, batch_size, num_workers, recompute):
    """{filename: road-average prediction} on the test split, cached next to the checkpoint."""
    cache = ckpt / "predictions_test.csv"
    if cache.exists() and not recompute:
        with open(cache) as f:
            return {r["file"]: float(r["pred"]) for r in csv.DictReader(f)}
    model, image_processor = load_heatmap_checkpoint(ckpt, device)
    model.to(device).eval()
    tokens = None
    if getattr(model, "use_global_encoder_token", False) and not getattr(model, "oracle_global_token", False):
        tokens = global_token_dir(model.global_encoder_checkpoint, "test")
        tokens = tokens if tokens.is_dir() else None  # else the model runs its global encoder itself
    test_set = RoadSnowDataset(dataset_dir / "test", image_processor, history_len=0, global_token_dir=tokens)
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_batch)
    preds = []
    with torch.no_grad():
        for pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels, *extras in tqdm(loader, desc=ckpt.parent.name):
            extra = {k: v.to(device) for k, v in extras[0].items()} if extras else {}
            _, p, *_ = model(pixel_values=pixel_values.to(device), segmentation=segmentation.to(device),
                             segmentation_history=None if segmentation_history is None else segmentation_history.to(device),
                             history_pixel_values=history_pixel_values.to(device), timestamps=timestamps.to(device),
                             labels=None, **extra)
            preds.extend(p.float().cpu().tolist())
    result = {Path(path).name: pred for path, pred in zip(test_set.paths, preds)}
    with open(cache, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "pred"])
        writer.writerows(result.items())
    return result


def csv_predictions(path, column, test_files):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["file"] in test_files]
    return {r["file"]: float(r[column]) for r in rows if r[column] not in ("", "nan")}


def structure_rows(ckpt):
    """{filename: {metric: value}} from train.py's structure_metrics_test.csv, if any."""
    for folder in (ckpt, ckpt.parent):
        path = folder / "structure_metrics_test.csv"
        if path.exists():
            with open(path) as f:
                return {r["image"]: r for r in csv.DictReader(f)}
    return {}


def metrics(files, labels, preds, structure):
    y, p = np.array([labels[f] for f in files]), np.array([preds[f] for f in files])
    y_bin, p_bin = round_half_up(y), round_half_up(np.clip(p, 0, 10))
    present = np.unique(y_bin)
    out = {
        "n": len(files),
        "mae": np.abs(p - y).mean(),
        "spearman": spearmanr(y, p).correlation if len(files) > 2 and np.ptp(y) > 0 else math.nan,
        "accuracy": (y_bin == p_bin).mean(),
        "within1_accuracy": (np.abs(y_bin - p_bin) <= 1).mean(),
        "macro_accuracy": np.mean([(p_bin[y_bin == c] == c).mean() for c in present]),
    }
    for name in STRUCTURE:  # same averaging as train.py: non-NaN values; heat_std only on scored images
        values = [float(structure[f][name]) for f in files if f in structure
                  and not (name == "heat_std" and structure[f].get("skipped"))
                  and structure[f][name] not in ("", "nan")]
        values = [v for v in values if not math.isnan(v)]
        out[name] = np.mean(values) if values else math.nan
    return out, y_bin, p_bin


def save_confusion(y_bin, p_bin, folder, title):
    matrix = np.zeros((11, 11), dtype=int)
    np.add.at(matrix, (y_bin, p_bin), 1)
    with open(folder / "confusion.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label\\pred", *CLASSES])
        writer.writerows([c, *row] for c, row in zip(CLASSES, matrix))
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.imshow(matrix, cmap="Blues")
    for i in CLASSES:
        for j in CLASSES:
            if matrix[i, j]:
                ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xticks(CLASSES); ax.set_yticks(CLASSES)
    ax.set_xlabel("predicted (rounded)"); ax.set_ylabel("label (rounded)"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(folder / "confusion.png", dpi=120); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="NAME=checkpoint_dir or NAME=file.csv:column")
    parser.add_argument("--out-dir", default="reports/eval")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--recompute", action="store_true", help="ignore cached predictions_test.csv")
    args = parser.parse_args()

    dataset_dir, out_dir = Path(args.dataset_dir), Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_files = sorted(p.name for p in (dataset_dir / "test").glob("*.jpeg"))
    labels = {f: float(f.split("_", 1)[0]) for f in test_files}
    train_cameras = {camera_of(p.name) for p in (dataset_dir / "train").glob("*.jpeg")}
    subsets = {"all": test_files, "unseen_cam": [f for f in test_files if camera_of(f) not in train_cameras]}
    for net in sorted({camera_of(f).rsplit("--", 1)[-1] for f in test_files}, key=int):
        subsets[f"net--{net}"] = [f for f in test_files if camera_of(f).rsplit("--", 1)[-1] == net]

    summary = []
    for spec in args.run:
        name, source = spec.split("=", 1)
        if ":" in source and source.split(":", 1)[0].endswith(".csv"):
            path, column = source.split(":", 1)
            preds, structure = csv_predictions(path, column, set(test_files)), {}
        else:
            ckpt = Path(source)
            preds = heatmap_predictions(ckpt, dataset_dir, device, args.batch_size, args.num_workers, args.recompute)
            structure = structure_rows(ckpt)
        missing = [f for f in test_files if f not in preds]
        if missing:
            print(f"warning: {name}: no prediction for {len(missing)} test images (e.g. {missing[0]}); left out")

        folder = out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "predictions.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "label", "pred", "camera", "unseen_cam"])
            writer.writerows([f_, labels[f_], preds[f_], camera_of(f_), camera_of(f_) not in train_cameras]
                             for f_ in test_files if f_ in preds)

        print(f"\n=== {name} ({source}){'' if structure else '  [no structure metrics]'}")
        print(f"  {'subset':<11} {'n':>4} {'MAE':>6} {'spear':>6} {'acc':>6} {'acc±1':>6} {'macro':>6}"
              + "".join(f" {m[:10]:>10}" for m in STRUCTURE))
        for subset, files in subsets.items():
            files = [f for f in files if f in preds]
            if not files:
                continue
            m, y_bin, p_bin = metrics(files, labels, preds, structure)
            if subset == "all":
                save_confusion(y_bin, p_bin, folder, f"{name}: test (n={len(files)})")
            print(f"  {subset:<11} {m['n']:>4} {m['mae']:>6.3f} {m['spearman']:>6.3f} {m['accuracy']:>6.3f} "
                  f"{m['within1_accuracy']:>6.3f} {m['macro_accuracy']:>6.3f}"
                  + "".join(f" {m[s]:>10.3f}" for s in STRUCTURE))
            summary.append({"run": name, "subset": subset, **m})

    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nwrote {out_dir / 'summary.csv'} and per-run folders in {out_dir}")


if __name__ == "__main__":
    main()

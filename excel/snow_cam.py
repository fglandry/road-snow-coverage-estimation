"""Training-free snow maps with ExCEL's CLIP, saved as teacher heatmaps for the snow repo.

Per 16x16 patch: p(snow) = softmax(100 * cos(patch, [snow text, bare-road text]))[snow].
No per-image rescaling, so a bare road stays low and its road average is a snow amount.
The "par" variant is then smoothed along image edges with PAR (ExCEL).

Outputs, in the snow repo's teacher format (use with --teacher-structural <out-dir>/par):
    <out-dir>/{par,nopar}/teacher_heatmaps/<split>/<stem>.pt   float16 (224, 224), 0-10
    <out-dir>/stats.csv, <out-dir>/viz/*.png

Run from the ExCEL root (excel env):
    python tools/snow_cam.py --data-dir ../road-snow-coverage-estimation/dataset/stratified \
        --mask-dir ../road-snow-coverage-estimation/dataset/segmented \
        --out-dir ../road-snow-coverage-estimation/checkpoints/excel_tse
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path
sys.path.append("./")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from torchvision.transforms import Compose, Normalize, ToTensor
from tqdm import tqdm
import clip
from model.load_attr import attr_aggregate
from utils.PAR import PAR

CLASSES = ["snow on the road", "bare road"]  # keys of --attr-json, in this order
SAVE = 224

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", required=True)
parser.add_argument("--mask-dir", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--no-tse", action="store_true", help="class names only (ablation)")
parser.add_argument("--attr-json", default="./attributes_text/descriptors_snow_bare_road.json")
parser.add_argument("--num-attri", type=int, default=16)
parser.add_argument("--size", type=int, default=320, help="CLIP input size; grid = size/16 (320 -> 20x20, 448 -> 28x28)")
args = parser.parse_args()
SIZE, GRID = args.size, args.size // 16
out = Path(args.out_dir)

model, _ = clip.load("ExCEL_ViT-B/16", device="cuda")
model.visual.reload_self_attn(layers=6, feat_size=GRID, mode="train")
par = PAR(num_iter=20, dilations=[1, 2, 4, 8, 12, 24]).cuda()
normalize = Compose([ToTensor(), Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])

with torch.no_grad():
    text = clip.encode_text_with_prompt_ensemble(model, CLASSES, "cuda", prompt_templates=["a photo of {}."]).float()
    if not args.no_tse:  # ExCEL's TSE; bank cached per json content
        name = "snow_road_" + hashlib.md5(Path(args.attr_json).read_bytes()).hexdigest()[:8]
        text = attr_aggregate(text, name, len(CLASSES), args.num_attri, args.attr_json)[0].t()
    text = text / text.norm(dim=-1, keepdim=True)

for v in ("par", "nopar"):
    (out / v / "teacher_heatmaps").mkdir(parents=True, exist_ok=True)
    (out / v / "teacher_heatmaps" / "config.json").write_text(json.dumps({"grid_shape": [GRID, GRID]}))
(out / "viz").mkdir(exist_ok=True)

rows, shown = [], {}
for split in ("train", "val", "test"):
    for v in ("par", "nopar"):
        (out / v / "teacher_heatmaps" / split).mkdir(exist_ok=True)
    for path in tqdm(sorted((Path(args.data_dir) / split).glob("*.jpeg")), desc=split):
        label = float(path.name.split("_", 1)[0])
        camera, ts = path.stem[path.stem.index("cam"):].rsplit("_", 1)
        image = Image.open(path).convert("RGB")
        x = F.interpolate(normalize(image)[None].cuda(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feats, _, _ = clip.generate_clip_fts(x, model, return_weights=True)
            patches = feats[0, 1:].float()
            patches = patches / patches.norm(dim=-1, keepdim=True)
            p = (100 * patches @ text.t()).softmax(-1)                     # (400, 2): [snow, bare]
            p = F.interpolate(p.t().reshape(1, 2, GRID, GRID), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            maps = {"nopar": p[0, 0], "par": par(x, p)[0, 0]}
        road = torch.from_numpy(np.array(Image.open(Path(args.mask_dir) / camera / f"{camera}_{ts}.png")
                                         .convert("L").resize((SAVE, SAVE), Image.NEAREST)) > 127).cuda()
        row = {"split": split, "file": path.name, "label": label, "network": camera.rsplit("--", 1)[-1]}
        for v, m in maps.items():
            m = F.interpolate(m[None, None], size=(SAVE, SAVE), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1) * 10
            torch.save(m.half().cpu().clone(), out / v / "teacher_heatmaps" / split / f"{path.stem}.pt")
            row[v] = m[road].mean().item() if road.any() else float("nan")
            maps[v] = np.where(road.cpu().numpy(), m.cpu().numpy(), np.nan)
        rows.append(row)

        score = int(round(label))
        if shown.get(score, 0) < 3:  # 3 examples per score: image | nopar | par
            shown[score] = shown.get(score, 0) + 1
            img = np.array(image.resize((SAVE, SAVE)))
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
            axes[0].imshow(img); axes[0].set_title(f"label {label:g}")
            for ax, v in zip(axes[1:], ("nopar", "par")):
                ax.imshow(img); ax.imshow(maps[v], cmap="jet", vmin=0, vmax=10, alpha=0.6)
                ax.set_title(f"{v}: road mean {row[v]:.1f}")
            for ax in axes: ax.axis("off")
            fig.tight_layout(); fig.savefig(out / "viz" / f"score{score:02d}_{path.stem}.png", dpi=80); plt.close(fig)

with open(out / "stats.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

for v in ("nopar", "par"):
    print(f"\n[{v}]  road mean x10 vs label")
    for net in ["all"] + sorted({r["network"] for r in rows}, key=int):
        rs = [r for r in rows if (net == "all" or r["network"] == net) and not np.isnan(r[v])]
        y, pred = np.array([r["label"] for r in rs]), np.array([r[v] for r in rs])
        print(f"  {net:>4}  n={len(rs):4d}  MAE={np.abs(pred - y).mean():.2f}  spearman={spearmanr(y, pred).correlation:.3f}"
              f"  mean@0={pred[y == 0].mean() if (y == 0).any() else float('nan'):.2f}"
              f"  mean@10={pred[y == 10].mean() if (y == 10).any() else float('nan'):.2f}")

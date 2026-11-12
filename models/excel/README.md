# ExCEL

Adapted from <https://github.com/zwyang6/ExCEL> (commit `2cd7f510`, June 2025):
Yang et al., *Exploring CLIP's Dense Knowledge for Weakly Supervised Semantic
Segmentation*, CVPR 2025.

**License:** the ExCEL repository has no license file, so its code is not
explicitly licensed for reuse. Check with its authors before redistributing
this folder. The `clip/` code derives from OpenAI CLIP (MIT) and CLIP Surgery.

## What is included

| File | From | Changes |
|---|---|---|
| `model_excel.py` | `model/model_excel.py` | Classes, background texts, prompt and attribute files are arguments. No CUDA hard-coding. Adds `lam()` and `refined_lam()`. |
| `load_attr.py` | `model/load_attr.py` | Explicit paths. Bank built with the model's own text encoder. Device-agnostic. |
| `clip/` | `clip/` | No `.cuda()` in `generate_clip_fts`. `ftfy` is optional. No `pkg_resources`. |
| `segformer_head.py`, `decoder/` | `model/segformer_head.py`, `model/decoder/{TransDecoder,myAtt}.py` | Unused `mmcv` import removed. |
| `affinity.py`, `par.py` | `utils/affutils.py`, `utils/PAR.py` | No `.cuda()`. |
| `class_names.py` | `datasets/clip_text.py` | None. |
| `attributes_text/` | `attributes_text/` (VOC files) | Adds `descriptors_road_snow.json`, written for this project. |
| `road_snow.py` | new | Road-snow texts and `build_road_snow_excel()`. |

Not included:
- training, datasets and evaluation scripts;
- the COCO files;
- the unused backbones and decoders;
- dense CRF.

On the PASCAL VOC defaults, the outputs match the original code exactly on
the same input (attribute maps, attention and refined labels).

## Usage

```python
from models.excel import build_road_snow_excel, CLIP_MEAN, CLIP_STD

model = build_road_snow_excel(device="cuda").cuda().eval()  # first run downloads CLIP ViT-B/16 to ~/.cache/clip
x = ...                          # (b, 3, h, w), h and w multiples of 16, normalized with CLIP_MEAN / CLIP_STD
lam = model.lam(x, flip=True)    # (b, 1, h/16, w/16) snow localization in [0, 1]
label, cams = model.refined_lam(x[:1])  # full training-free pipeline (affinity + PAR), one image
```

- `lam()` is the training-free part of ExCEL: TSE (text enrichment) and SVC
  (static visual calibration). It is min-max normalized per image, so it gives
  *where* snow is relative to the rest of the image, not *how much* there is.
  An image without snow still gets a map that reaches 1.
- `calibrated=True` uses the LVC head, which is randomly initialized until
  trained with ExCEL's recipe (not included).
- The road-snow texts are a starting point; the maps depend strongly on them.
  These texts are the class, background, prompt and descriptions in
  `road_snow.py` and `attributes_text/descriptors_road_snow.json`. After
  editing the descriptions, delete the matching `*_embedding_bank.pth` so it
  is rebuilt.

"""ExCEL set up for road snow (instead of PASCAL VOC's 20 classes): one
foreground class, road-scene background texts, and the LLM-style attribute
descriptions in attributes_text/descriptors_road_snow.json (written for this
project, in the format of ExCEL's GPT-4 descriptor files). All of them are
starting points to tune: the maps depend strongly on the texts.

Usage:
    from models.excel import build_road_snow_excel
    model = build_road_snow_excel(device="cuda")
    lam = model.lam(images)  # (b, 1, h/16, w/16) in [0, 1]; images CLIP-normalized
"""

from .model_excel import ATTRIBUTES_DIR, ExCEL_model

ROAD_SNOW_CLASSES = ["snow"]
ROAD_SNOW_BACKGROUND = [
    "asphalt road", "bare pavement", "wet asphalt", "lane marking", "sky", "cloud", "tree", "grass",
    "building", "wall", "car", "truck", "pole", "traffic sign", "guardrail", "bridge", "mountain",
]
ROAD_SNOW_PROMPTS = ("a photo of {} on a road.",)
ROAD_SNOW_ATTR_JSON = ATTRIBUTES_DIR / "descriptors_road_snow.json"
ROAD_SNOW_ATTR_CLUSTERS = 6  # VOC's ratio: 112 clusters for 400 descriptions; here 20
ROAD_SNOW_ATTR_BANK = ATTRIBUTES_DIR / f"road_snow_desc_clip_ViT-B-16_cluster_{ROAD_SNOW_ATTR_CLUSTERS}_embedding_bank.pth"


def build_road_snow_excel(img_size=224, device="cpu", **kwargs):
    """ExCEL_model with the road-snow texts; kwargs override any argument."""
    config = dict(class_names=ROAD_SNOW_CLASSES, background_names=ROAD_SNOW_BACKGROUND,
                  prompt_templates=ROAD_SNOW_PROMPTS, attr_json=ROAD_SNOW_ATTR_JSON,
                  attr_bank=ROAD_SNOW_ATTR_BANK, num_attr_clusters=ROAD_SNOW_ATTR_CLUSTERS,
                  img_size=img_size, device=device)
    config.update(kwargs)
    return ExCEL_model(**config)

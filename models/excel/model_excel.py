"""ExCEL (Yang et al., "Exploring CLIP's Dense Knowledge for Weakly
Supervised Semantic Segmentation", CVPR 2025): patch-text alignment on a
frozen CLIP ViT-B/16 for class localization maps from image-level labels.

  - Text Semantic Enrichment (TSE): each class's text embedding is enriched
    with LLM-written attribute descriptions (see load_attr.py).
  - Static Visual Calibration (SVC): training-free -- CLIP surgery on the last
    blocks of the visual encoder (clip/clip_surgery_model.py) gives the
    patch features compared with the texts. `lam()` returns these maps.
  - Learnable Visual Calibration (LVC): a small trained head
    (decoder_fts_fuse + decoder) whose features recalibrate the surgery
    attention (`forward(img, ex_feats=...)`); needs ExCEL's training or its
    released checkpoints.

Adapted from https://github.com/zwyang6/ExCEL (model/model_excel.py, commit
2cd7f510). Changes from the original: the class names, background names,
prompt template and attribute files are constructor arguments (the original
picked the VOC or COCO lists from num_classes and dataset_name), nothing is
hard-coded to CUDA, and `lam()` / `refined_lam()` wrap its training-free
inference (tools/infer_lam.py, utils/camutils.py). The defaults reproduce
the original's PASCAL VOC setup. forward() is unchanged.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import clip
from .affinity import refine_cams_with_aff, generate_cam_label
from .class_names import BACKGROUND_CATEGORY, new_class_names
from .decoder.TransDecoder import DecoderTransformer
from .load_attr import attr_aggregate, load_attr_bank
from .par import PAR
from .segformer_head import SegFormerHead

ATTRIBUTES_DIR = Path(__file__).resolve().parent / "attributes_text"
VOC_ATTR_JSON = ATTRIBUTES_DIR / "descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json"
VOC_ATTR_BANK = ATTRIBUTES_DIR / "pascal_voc_desc_clip_ViT-B-16_gpt4.0_cluster_112_embedding_bank.pth"

# CLIP's own normalization: inputs to ExCEL_model must be normalized with it
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ExCEL_model(nn.Module):
    def __init__(self, clip_model="ExCEL_ViT-B/16", embedding_dim=256, in_channels=768,
                 class_names=new_class_names, background_names=BACKGROUND_CATEGORY,
                 prompt_templates=("a clean origami {}.",),
                 attr_json=VOC_ATTR_JSON, attr_bank=VOC_ATTR_BANK, num_attr_clusters=112,
                 img_size=320, mode="train", device="cpu", clip_download_root=None):
        """class_names: the foreground classes (one map each); background_names:
        texts that compete with them in the patch-text alignment (no maps).
        attr_json: {class name: [description, ...]} for the foreground classes,
        in class_names' order; attr_bank: its clustered attribute bank (.pth),
        built from attr_json with num_attr_clusters clusters on first use.
        img_size: the input side the positional embedding is resized for (any
        multiple of 16 works; others are interpolated per call)."""
        super().__init__()
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names) + 1  # + background, as in the original
        self.embedding_dim = embedding_dim

        self.encoder, _ = clip.load(clip_model, device=device, download_root=clip_download_root)
        self.encoder.visual.reload_self_attn(layers=6, feat_size=img_size // 16, mode=mode)
        self.encoder.eval()
        for param in self.encoder.parameters():  # frozen, as in the original (only the LVC head trains)
            param.requires_grad_(False)
        self.in_channels = in_channels

        self.decoder_fts_fuse = SegFormerHead(in_channels=self.in_channels, embedding_dim=self.embedding_dim,
                                              num_classes=self.num_classes, index=12)
        self.decoder = DecoderTransformer(width=self.embedding_dim, layers=3, heads=8, output_dim=self.num_classes)

        with torch.no_grad():
            integral_text_features = clip.encode_text_with_prompt_ensemble(
                self.encoder, self.class_names + list(background_names), device,
                prompt_templates=list(prompt_templates))
            bank = load_attr_bank(attr_bank, self.encoder, attr_json, num_attr_clusters, device=device)
            text_attr, attr_flag = attr_aggregate(integral_text_features, bank, self.num_classes - 1)
        # buffers: follow .to(device), not trained, not in state_dict (persistent=False),
        # so ExCEL's released checkpoints still load
        self.register_buffer("integral_text_features", integral_text_features, persistent=False)
        self.register_buffer("text_attr", text_attr, persistent=False)
        self.register_buffer("attr_flag", attr_flag, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # always frozen
        return self

    def get_param_groups(self):
        param_groups = [[], [], [], []]  # backbone; backbone_norm; cls_head; seg_head;
        for param in list(self.decoder.parameters()):
            param_groups[3].append(param)
        for param in list(self.decoder_fts_fuse.parameters()):
            param_groups[3].append(param)
        return param_groups

    def forward(self, img, ex_feats=None):
        """As in the original. img: (b, 3, h, w), CLIP-normalized, h and w
        multiples of 16. Without ex_feats: (seg logits, LVC features,
        training-free attribute maps (b, h/16*w/16, num_classes - 1), the
        encoder's attention weights, LVC affinity). With ex_feats (the LVC
        features): only the calibrated attribute maps."""
        if ex_feats is not None:
            image_features_, attn_weights_, all_feats_ = clip.generate_clip_fts(img, self.encoder, return_weights=True, ex_feats=ex_feats)
            attr_maps_raw_ = clip.clip_feature_surgery(image_features_, self.text_attr.permute(1, 0))[:, 1:, :self.num_classes - 1]
            return attr_maps_raw_

        b, c, h, w = img.shape
        self.encoder.eval()
        image_features, attn_weights, all_feats = clip.generate_clip_fts(img, self.encoder, return_weights=True)
        attr_maps_raw = clip.clip_feature_surgery(image_features, self.text_attr.permute(1, 0))[:, 1:, :self.num_classes - 1]

        all_img_tokens = all_feats[:, :, 1:, ...]
        all_img_tokens = all_img_tokens.permute(0, 1, 3, 2)
        all_img_tokens = all_img_tokens.reshape(12, b, all_img_tokens.size(-2), h // 16, w // 16)  # (12, b, c, h, w)

        fts = self.decoder_fts_fuse(all_img_tokens)
        attn_fts = fts.clone()

        seg, seg_attn_weight_list = self.decoder(fts)

        f_b, f_c, f_h, f_w = attn_fts.shape
        attn_fts_flatten = attn_fts.reshape(f_b, f_c, f_h * f_w)
        attn_fts_flatten = F.normalize(attn_fts_flatten, dim=1)
        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)
        attn_pred = (attn_pred - torch.mean(attn_pred) * 1.) * 3.0
        attn_pred = torch.sigmoid(attn_pred)

        return seg, attn_fts.clone().detach(), attr_maps_raw, attn_weights, attn_pred

    def fused_features(self, img):
        """The LVC branch's input, as in forward: the frozen encoder's 12
        layers of patch tokens fused by decoder_fts_fuse -> (b, embedding_dim,
        h/16, w/16). Trainable (decoder_fts_fuse); `self.decoder(...)` then
        gives (seg logits (b, num_classes, h/16, w/16), attention weights)."""
        b, _, h, w = img.shape
        self.encoder.eval()
        _, _, all_feats = clip.generate_clip_fts(img, self.encoder, return_weights=True)
        all_img_tokens = all_feats[:, :, 1:, ...].permute(0, 1, 3, 2)
        all_img_tokens = all_img_tokens.reshape(12, b, all_img_tokens.size(-2), h // 16, w // 16)
        return self.decoder_fts_fuse(all_img_tokens)

    @torch.no_grad()
    def lam(self, img, calibrated=False, flip=False):
        """Localization attribute maps: (b, num_classes - 1, h/16, w/16), one
        per foreground class, each min-max normalized to [0, 1] over the
        image's patches -- so they say *where* a class is relative to the
        rest of the image, not *how much* of it there is (an image without
        the class still gets a map reaching 1). calibrated: use the LVC head
        (needs trained weights); flip: also run the mirrored image and keep
        the max, as ExCEL's cure_attr_map_flip (then renormalized)."""
        b, _, h, w = img.shape
        inputs = torch.cat([img, img.flip(-1)], dim=0) if flip else img
        if calibrated:
            attr_maps = self(inputs, ex_feats=self(inputs)[1])
        else:
            attr_maps = self(inputs)[2]
        lam = attr_maps.permute(0, 2, 1).reshape(inputs.shape[0], -1, h // 16, w // 16)
        if flip:
            lam = torch.max(lam[:b], lam[b:].flip(-1))
            lam = lam + F.adaptive_max_pool2d(-lam, (1, 1))
            lam = lam / (F.adaptive_max_pool2d(lam, (1, 1)) + 1e-5)
        return lam

    @torch.no_grad()
    def refined_lam(self, img, class_present=None, caa_thre=0.79, par_iters=20, calibrated=False):
        """ExCEL's full training-free pipeline for one image (tools/infer_lam.py):
        maps refined with the encoder's attention affinity (only around each
        map's high-score boxes, `caa_thre`), upsampled to the input size, a
        background map (1 - max), and PAR pixel refinement on the image's
        colors (on the normalized input, as ExCEL; PAR's color affinity is
        scale-invariant). img: (1, 3, h, w) CLIP-normalized; class_present:
        bool per foreground class (the image-level labels; default all).
        Returns (refined label map (h, w): 0 background, k class k-1;
        normalized maps (1 + n present, h, w), background first)."""
        assert img.shape[0] == 1, "refined_lam takes one image"
        h, w = img.shape[-2:]
        _, _, attr_maps, attn_weights, attn_pred = self(img)
        if class_present is None:
            class_present = torch.ones(self.num_classes - 1, dtype=torch.bool)
        seg_attn = attn_pred[0].unsqueeze(0) if calibrated else None
        refined, cls_lst = refine_cams_with_aff(attr_maps[0], attn_weights[:, 0], torch.as_tensor(class_present),
                                                size=(h, w), seg_attn=seg_attn, caa_thre=caa_thre)
        cams = generate_cam_label(refined, w, h).to(img.device)
        cams = torch.cat([1 - cams.max(dim=0, keepdim=True)[0], cams], dim=0)
        par = PAR(num_iter=par_iters, dilations=[1, 2, 4, 8, 12, 24]).to(img.device)
        refined_cams = par(img.float(), cams.unsqueeze(0).float())
        valid_key = torch.from_numpy(np.pad(cls_lst.numpy() + 1, (1, 0), mode="constant")).to(img.device)
        return valid_key[refined_cams.argmax(dim=1)][0], cams

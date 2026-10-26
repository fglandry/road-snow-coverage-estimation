"""A small standalone ViT regressor applied to individual image patches
(rather than a whole frame), used by SnowCoverageRegressor to refine its
prediction using only the sub-regions of the current frame that lie fully
inside the road-snow segmentation mask."""

import torch.nn as nn
from transformers import AutoModel


class PatchRegressor(nn.Module):
    """Regresses a snow-coverage score in [0, score_max] from a single image
    patch, using its own ViT backbone -- independent of any backbone used
    elsewhere in the model."""

    def __init__(self, backbone_name="google/vit-base-patch16-224-in21k", score_max=10.0):
        super().__init__()
        self.backbone_name = backbone_name
        self.score_max = score_max
        self.backbone = AutoModel.from_pretrained(backbone_name)

        if hasattr(self.backbone.config, "hidden_size"):
            hidden_size = self.backbone.config.hidden_size
        else:
            hidden_size = self.backbone.config.hidden_sizes[-1]

        # the resolution this backbone's positional embeddings were trained
        # for -- callers should resize patches to this before calling forward
        self.image_size = getattr(self.backbone.config, "image_size", 224)

        self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, patches):
        """patches: (N, 3, image_size, image_size) -- independent image
        patches, already resized to `self.image_size`. Returns (N,) scores
        in [0, score_max]."""
        outputs = self.backbone(pixel_values=patches)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = pooled.flatten(1)
        raw = self.regressor(pooled).squeeze(-1)
        return raw.sigmoid() * self.score_max

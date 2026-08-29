"""Custom PyTorch model definitions for road snow coverage regression."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel


class SnowCoverageBasicRegressor(nn.Module):
    """Regression head on top of a Hugging Face vision backbone."""

    def __init__(self, backbone_name):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = AutoModel.from_pretrained(backbone_name)

        # build regressor
        if hasattr(self.backbone.config, "hidden_size"):
            self.regressor = nn.Linear(self.backbone.config.hidden_size, 1)
        else:
            hidden_size = self.backbone.config.hidden_sizes[-1]
            self.regressor = nn.Linear(hidden_size, 1)

    def forward(self, pixel_values, labels=None):
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = pooled.flatten(1)
        preds = self.regressor(pooled).squeeze(-1)

        loss = None
        if labels is not None:
            loss = F.mse_loss(preds, labels)
        return loss, preds

class SnowCoverageRegressor(nn.Module):
    """Regression on the current frame plus a sequence of past frames from the
    same camera. All frames are encoded by the same backbone (sequentially, to
    keep peak activation memory down), concatenated in temporal order, and
    projected down before the final regression layer -- unlike mean-pooling,
    this preserves which frame is more recent.
    """

    def __init__(self, backbone_name, history_len):
        super().__init__()
        self.backbone_name = backbone_name
        self.history_len = history_len
        self.backbone = AutoModel.from_pretrained(backbone_name)

        if hasattr(self.backbone.config, "hidden_size"):
            hidden_size = self.backbone.config.hidden_size
        else:
            hidden_size = self.backbone.config.hidden_sizes[-1]
        self.projection = nn.Linear((history_len + 1) * hidden_size, hidden_size)
        self.regressor = nn.Linear(hidden_size, 1)

    def _encode(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return pooled.flatten(1)

    def forward(self, pixel_values, history_pixel_values, labels=None):
        history_len = history_pixel_values.shape[1]

        embeddings = []
        for t in range(history_len):
            embeddings.append(self._encode(history_pixel_values[:, t]))
        embeddings.append(self._encode(pixel_values))

        combined = torch.cat(embeddings, dim=-1)
        combined = self.projection(combined)
        preds = self.regressor(combined).squeeze(-1)

        loss = None
        if labels is not None:
            loss = F.mse_loss(preds, labels)
        return loss, preds

def save_checkpoint(model, image_processor, path):
    """Save model weights (state_dict) and the image processor to `path`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "backbone_name": model.backbone_name,
        "history_len": model.history_len,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path / "model.pt")
    image_processor.save_pretrained(path)


def load_checkpoint(path, device):
    """Load a model + image processor previously saved with save_checkpoint."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location=device, weights_only=True)
    model = SnowCoverageRegressor(checkpoint["backbone_name"], checkpoint["history_len"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    image_processor = AutoImageProcessor.from_pretrained(path)
    return model, image_processor

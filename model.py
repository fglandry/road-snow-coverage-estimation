"""Custom PyTorch model definitions for road snow coverage regression."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

from time_embeddings import TimeEmbedding


class SnowCoverageEmbeddingRegressor(nn.Module):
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

    def forward(self, pixel_values, labels=None, **kwargs):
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
    keep peak activation memory down), then a small Transformer encoder attends
    over the sequence (with a learned position embedding so it knows which
    frame is more recent) before regressing off the current frame's output.
    """

    def __init__(self, backbone_name, history_len, num_heads=8, num_layers=2, pretrained_backbone=None):
        super().__init__()
        self.backbone_name = backbone_name
        self.history_len = history_len
        self.backbone = AutoModel.from_pretrained(backbone_name)

        if pretrained_backbone is not None:
            self.backbone.load_state_dict(load_backbone_state_dict(pretrained_backbone))
            print(f"Loaded pretrained backbone weights from {pretrained_backbone}")
            for param in self.backbone.parameters():
                param.requires_grad = False

        if hasattr(self.backbone.config, "hidden_size"):
            hidden_size = self.backbone.config.hidden_size
        else:
            hidden_size = self.backbone.config.hidden_sizes[-1]

        self.position_embedding = nn.Parameter(torch.zeros(history_len + 1, hidden_size))
        self.time_embedding = TimeEmbedding(hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regressor = nn.Linear(hidden_size, 1)

    def _encode(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return pooled.flatten(1)

    def forward(self, pixel_values, history_pixel_values, timestamps, labels=None):
        history_len = history_pixel_values.shape[1]

        embeddings = []
        for t in range(history_len):
            embeddings.append(self._encode(history_pixel_values[:, t]))
        embeddings.append(self._encode(pixel_values))

        sequence = torch.stack(embeddings, dim=1)  # (batch, history_len + 1, hidden_size)

        # relative to the oldest frame, computed in double precision since raw
        # unix timestamps lose seconds-level precision in float32
        relative_timestamps = (timestamps - timestamps[:, -1:]).float()
        time_emb = self.time_embedding(relative_timestamps.unsqueeze(-1))

        sequence = sequence + time_emb # + self.position_embedding
        encoded = self.temporal_encoder(sequence)

        current_embedding = encoded[:, -1]
        preds = self.regressor(current_embedding).squeeze(-1)

        loss = None
        if labels is not None:
            loss = F.mse_loss(preds, labels)
        return loss, preds

def load_backbone_state_dict(path):
    """Extract just the `backbone.*` weights from a checkpoint saved by
    save_checkpoint. Works regardless of which model class saved it (e.g.
    SnowCoverageBasicRegressor or SnowCoverageRegressor), since both name
    their backbone attribute `backbone`."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    prefix = "backbone."
    return {k[len(prefix):]: v for k, v in checkpoint["state_dict"].items() if k.startswith(prefix)}


def save_checkpoint(model, image_processor, path):
    """Save model weights (state_dict) and the image processor to `path`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "backbone_name": model.backbone_name,
        "history_len": model.history_len if hasattr(model, "history_len") else 0,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path / "model.pt")
    image_processor.save_pretrained(path)


def load_checkpoint(args, path, device):
    """Load a model + image processor previously saved with save_checkpoint."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location=device, weights_only=True)
    if args.encoder_only:
        model = SnowCoverageEmbeddingRegressor(checkpoint["backbone_name"])
    else:
        model = SnowCoverageRegressor(checkpoint["backbone_name"], checkpoint["history_len"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    image_processor = AutoImageProcessor.from_pretrained(path)
    return model, image_processor

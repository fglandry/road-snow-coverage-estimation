"""A CNN encoder + FPN decoder model that predicts a dense per-pixel snow-level
heatmap (values in [0, 10]) from the current RGB frame and its road
segmentation mask.

There's no per-pixel ground truth for snow level, only one global label per
image -- so supervision works by averaging the heatmap over the segmented
(road) area only and comparing that scalar against the label; pixels outside
the mask are never supervised directly (only indirectly, through whatever the
CNN's receptive field mixes in from neighboring supervised pixels).

Architecture: ConvNeXt-Tiny encoder (multi-scale features at strides
4/8/16/32) -> a standard top-down FPN decoder -> 1x1 conv head -> sigmoid*10.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from transformers import AutoImageProcessor


def _expand_stem_conv(conv):
    """Returns a new Conv2d with one extra input channel appended, copying the
    original's weights and initializing the new channel to their mean, so the
    layer initially behaves close to the original pretrained one."""
    new_conv = nn.Conv2d(
        in_channels=conv.in_channels + 1,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :conv.in_channels] = conv.weight
        new_conv.weight[:, conv.in_channels:] = conv.weight.mean(dim=1, keepdim=True)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class ConvNeXtMultiScaleEncoder(nn.Module):
    """Wraps torchvision's ConvNeXt-Tiny, exposing its 4 stage outputs (strides
    4, 8, 16, 32) as a feature pyramid for an FPN decoder."""

    # indices into convnext_tiny().features whose output is one pyramid level
    _stage_indices = (1, 3, 5, 7)

    def __init__(self, in_channels=3, pretrained=True):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.features = convnext_tiny(weights=weights).features

        if in_channels != 3:
            stem = self.features[0][0]
            self.features[0][0] = _expand_stem_conv(stem)

        # discover each pyramid level's channel count with a dummy forward
        # pass, rather than hardcoding ConvNeXt-Tiny's specific widths
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 224, 224)
            self.out_channels = [feat.shape[1] for feat in self._forward_stages(dummy)]

    def _forward_stages(self, x):
        stage_outputs = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self._stage_indices:
                stage_outputs.append(x)
        return stage_outputs

    def forward(self, x):
        """Returns [C2, C3, C4, C5] feature maps at strides [4, 8, 16, 32]."""
        return self._forward_stages(x)


class FPNDecoder(nn.Module):
    """Standard top-down FPN: a 1x1 lateral conv unifies each pyramid level to
    `fpn_channels`, coarsest-to-finest upsample-and-add builds the merged
    pyramid, and each merged level is smoothed by a 3x3 conv. Returns only the
    finest (stride-4) smoothed level, for a single dense output map."""

    def __init__(self, in_channels_list, fpn_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, fpn_channels, kernel_size=1) for c in in_channels_list
        ])
        self.smooth_convs = nn.ModuleList([
            nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1) for _ in in_channels_list
        ])

    def forward(self, features):
        """features: [C2, C3, C4, C5], finest resolution first."""
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features)]

        merged = [laterals[-1]]
        for lateral in reversed(laterals[:-1]):
            upsampled = F.interpolate(merged[-1], size=lateral.shape[-2:], mode="nearest")
            merged.append(lateral + upsampled)
        merged.reverse()  # coarsest-first -> finest-first

        return self.smooth_convs[0](merged[0])  # finest (stride-4) level only


class UNetDecoderBlock(nn.Module):
    """Upsamples the coarser input to the skip connection's resolution,
    concatenates it, then fuses with two 3x3 convs (classic U-Net block)."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return x


class UNetDecoder(nn.Module):
    """Classic U-Net-style decoder: a bottleneck conv on the coarsest feature
    map, then coarsest-to-finest upsample + concat-skip-connection +
    double-conv fusion at each pyramid level (unlike FPNDecoder's lateral 1x1
    + additive top-down). Returns only the finest (stride-4) fused level."""

    def __init__(self, in_channels_list, decoder_channels=256):
        super().__init__()
        # in_channels_list: [C2, C3, C4, C5] channel counts, finest first
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels_list[-1], decoder_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        skip_channels_list = list(reversed(in_channels_list[:-1]))  # coarsest-to-finest skips
        self.blocks = nn.ModuleList([
            UNetDecoderBlock(decoder_channels, skip_c, decoder_channels) for skip_c in skip_channels_list
        ])

    def forward(self, features):
        """features: [C2, C3, C4, C5], finest resolution first."""
        x = self.bottleneck(features[-1])
        for block, skip in zip(self.blocks, reversed(features[:-1])):
            x = block(x, skip)
        return x  # finest (stride-4) level only


class PatchTokenTransformer(nn.Module):
    """Alternative to the CNN-encoder + FPN/U-Net decoder: patchifies the
    image into a grid_size x grid_size token grid (X, a strided conv, ViT
    style), runs a transformer encoder over the tokens (X'), then projects
    each token to a single snow-intensity logit:

        X  = patchify(image) + pos_embed          # (batch, N, d), N = grid_size^2
        X' = TransformerEncoder(X)
        logits = Linear(X')                       # (batch, N, 1)

    reshaped to (batch, 1, grid_size, grid_size) -- a coarse logit-space
    heatmap, one value per patch. Trained from scratch (no pretrained
    weights), unlike ConvNeXtMultiScaleEncoder."""

    def __init__(self, in_channels=3, image_size=224, grid_size=8, d_model=256,
                 num_heads=8, num_layers=4, dropout=0.1):
        super().__init__()
        assert image_size % grid_size == 0, "image_size must be divisible by grid_size"
        patch_size = image_size // grid_size
        self.grid_size = grid_size

        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        """x: (batch, in_channels, image_size, image_size). Returns logits:
        (batch, 1, grid_size, grid_size)."""
        tokens = self.patch_embed(x)  # (batch, d_model, grid_size, grid_size)
        batch, d_model, gh, gw = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)  # (batch, N, d_model)
        tokens = tokens + self.pos_embed

        tokens = self.transformer(tokens)  # (batch, N, d_model)
        logits = self.head(tokens)  # (batch, N, 1)
        return logits.transpose(1, 2).reshape(batch, 1, gh, gw)


class HeatmapRegressor(nn.Module):
    """Predicts a dense per-pixel snow-level heatmap from the current RGB
    frame, optionally with the segmentation mask as a 4th input channel.

    use_segmentation_channel=True:  input is [RGB, mask] (4 channels)
    use_segmentation_channel=False: input is RGB only (3 channels)

    Independently, forward's `mask_image` controls whether non-road pixels in
    the RGB channels are zeroed out first (orthogonal to
    use_segmentation_channel, which only controls the extra mask channel).

    use_unet_decoder=True uses UNetDecoder (upsample + concat skip connection
    + double-conv fusion) instead of the default FPNDecoder (lateral 1x1 +
    additive top-down) -- persisted through save/load_checkpoint since the two
    decoders have different state_dict keys/shapes.

    forward's `patch_token_transformer` switches to an entirely different
    pipeline instead of the CNN encoder + FPN/U-Net decoder: PatchTokenTransformer
    (see its docstring) produces a coarse grid_size x grid_size grid of logits
    directly, which is then upsampled to the full H x W the same way the CNN
    path's logits are -- so the output heatmap keeps the same (H, W) shape
    either way. Both pipelines are always built (it's a forward-time switch,
    not a construction-time one), so either can be used from the same instance.
    """

    def __init__(self, use_segmentation_channel=True, fpn_channels=256,
                 score_max=10.0, pretrained=True,
                 use_unet_decoder=True,
                 grid_size=56, transformer_d_model=256, transformer_heads=8, transformer_layers=4):
        super().__init__()
        self.use_segmentation_channel = use_segmentation_channel
        self.score_max = score_max
        self.use_unet_decoder = use_unet_decoder
        # PatchTokenTransformer's shape-determining hyperparameters, kept as
        # attributes (like the others above) so save_checkpoint can persist
        # them -- needed for load_checkpoint to reconstruct matching shapes
        self.grid_size = grid_size
        self.transformer_d_model = transformer_d_model
        self.transformer_heads = transformer_heads
        self.transformer_layers = transformer_layers

        in_channels = 4 if use_segmentation_channel else 3
        self.encoder = ConvNeXtMultiScaleEncoder(in_channels=in_channels, pretrained=pretrained)
        if use_unet_decoder:
            self.decoder = UNetDecoder(self.encoder.out_channels, decoder_channels=fpn_channels)
        else:
            self.decoder = FPNDecoder(self.encoder.out_channels, fpn_channels=fpn_channels)
        self.head = nn.Conv2d(fpn_channels, 1, kernel_size=1)

        self.patch_transformer = PatchTokenTransformer(
            in_channels=in_channels, grid_size=grid_size, d_model=transformer_d_model,
            num_heads=transformer_heads, num_layers=transformer_layers,
        )

    def forward(self, pixel_values, segmentation,
                labels=None,
                mask_image=False,
                patch_token_transformer=True,
                **kwargs):
        """pixel_values: (batch, 3, H, W). segmentation: (batch, H, W), road
        mask with values in [0, 1]. labels: (batch,) global snow-coverage
        target, if available. Accepts (and ignores) **kwargs so it can be
        called with the same generic keyword arguments (history_pixel_values,
        timestamps, add_segmentation_to_sequence, ...) used for
        SnowCoverageRegressor/SnowCoverageEmbeddingRegressor, e.g. from
        train.py's run_epoch.

        mask_image: if True, pixels outside the segmentation mask in
            pixel_values are set to 0 (a null value) before anything else --
            independent of use_segmentation_channel, which only controls
            whether the mask is also concatenated as an extra input channel.

        patch_token_transformer: if True, use PatchTokenTransformer (a coarse
            grid_size x grid_size patch-token transformer) instead of the CNN
            encoder + FPN/U-Net decoder. Either way the final heatmap is
            upsampled to the same (H, W) as pixel_values.

        Returns (loss, preds, heatmap):
          - heatmap: (batch, H, W) dense snow-level prediction, in [0, score_max]
          - preds: (batch,) heatmap averaged over the segmented (road) area
            only -- 0 for a sample whose mask is entirely empty
          - loss: MSE between preds and labels, or None if labels is None
        """
        height, width = pixel_values.shape[-2:]
        if mask_image:
            pixel_values = pixel_values * segmentation.unsqueeze(1)

        if self.use_segmentation_channel:
            model_input = torch.cat([pixel_values, segmentation.unsqueeze(1)], dim=1)
        else:
            model_input = pixel_values

        if patch_token_transformer:
            logits = self.patch_transformer(model_input)  # (batch, 1, grid_size, grid_size)
        else:
            features = self.encoder(model_input)
            decoded = self.decoder(features)
            logits = self.head(decoded)
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        heatmap = torch.sigmoid(logits).squeeze(1) * self.score_max  # (batch, H, W)

        # average over the segmented area only; pixels outside the mask don't
        # contribute (and never get a direct gradient from this loss)
        preds = (heatmap * segmentation).sum(dim=(1, 2)) / segmentation.sum(dim=(1, 2)).clamp(min=1e-6)

        loss = None
        if labels is not None:
            loss = F.mse_loss(preds, labels)
            # loss = F.huber_loss(preds, labels, delta=1.0)
        return loss, preds, heatmap


def save_checkpoint(model, image_processor, path):
    """Save model weights (state_dict) and the image processor to `path`,
    mirroring model.py's save_checkpoint for SnowCoverageRegressor."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "use_segmentation_channel": model.use_segmentation_channel,
        "score_max": model.score_max,
        "use_unet_decoder": model.use_unet_decoder,
        "grid_size": model.grid_size,
        "transformer_d_model": model.transformer_d_model,
        "transformer_heads": model.transformer_heads,
        "transformer_layers": model.transformer_layers,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path / "model.pt")
    image_processor.save_pretrained(path)


def load_checkpoint(path, device):
    """Load a HeatmapRegressor + image processor previously saved with
    save_checkpoint. Unlike model.py's load_checkpoint, doesn't need `args`
    since HeatmapRegressor isn't a family of related model classes."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location=device, weights_only=True)
    model = HeatmapRegressor(
        use_segmentation_channel=checkpoint.get("use_segmentation_channel", True),
        score_max=checkpoint.get("score_max", 10.0),
        use_unet_decoder=checkpoint.get("use_unet_decoder", True),
        grid_size=checkpoint.get("grid_size", 8),
        transformer_d_model=checkpoint.get("transformer_d_model", 256),
        transformer_heads=checkpoint.get("transformer_heads", 8),
        transformer_layers=checkpoint.get("transformer_layers", 4),
        pretrained=False,  # weights come from the checkpoint's state_dict instead
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    image_processor = AutoImageProcessor.from_pretrained(path)
    return model, image_processor

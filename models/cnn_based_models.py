import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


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

    def __init__(self, in_channels, skip_channels, out_channels, upsample_mode="nearest"):
        super().__init__()
        self.upsample_mode = upsample_mode
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        if self.upsample_mode == "nearest":
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        else:
            x = F.interpolate(x, size=skip.shape[-2:], mode=self.upsample_mode, align_corners=False)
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



class ImageGuidedUpsampler(nn.Module):
    """Learned upsampling of a coarse feature map (e.g. ExCEL's 14x14 at
    stride 16) to the full input resolution, guided by the image: a small
    CNN on the RGB input gives skip features at strides 8, 4, 2 and 1, and
    U-Net blocks (bilinear upsample + concat skip + double conv) bring the
    coarse features down to stride 1, where a 1x1 conv gives a residual logit.

    forward returns bilinear_upsample(coarse_logits) + residual; the residual
    head is zero-initialized, so before training the output is exactly the
    plain bilinear upsampling of coarse_logits, and training only learns the
    image-aligned detail (e.g. sharper snow/asphalt edges) on top of it."""

    def __init__(self, in_channels, image_channels=3, skip_channels=(32, 32, 64, 128)):
        super().__init__()
        # skip_channels: at strides 1, 2, 4, 8 (finest first)
        stages, previous = [], image_channels
        for i, channels in enumerate(skip_channels):
            stages.append(nn.Sequential(
                nn.Conv2d(previous, channels, kernel_size=3, stride=1 if i == 0 else 2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ))
            previous = channels
        self.image_stages = nn.ModuleList(stages)
        blocks, previous = [], in_channels
        for channels in reversed(skip_channels):  # coarsest skip first
            blocks.append(UNetDecoderBlock(previous, channels, channels, upsample_mode="bilinear"))
            previous = channels
        self.blocks = nn.ModuleList(blocks)
        self.residual_head = nn.Conv2d(previous, 1, kernel_size=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, coarse_features, coarse_logits, image):
        """coarse_features: (b, in_channels, h, w); coarse_logits: (b, 1, h, w);
        image: (b, image_channels, H, W). Returns (b, 1, H, W) logits."""
        skips, x = [], image
        for stage in self.image_stages:
            x = stage(x)
            skips.append(x)
        x = coarse_features
        for block, skip in zip(self.blocks, reversed(skips)):
            x = block(x, skip)
        base = F.interpolate(coarse_logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return base + self.residual_head(x)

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
    
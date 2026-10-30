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
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoImageProcessor

from models.model import load_checkpoint as load_regressor_checkpoint
from models.model import load_checkpoint as load_regressor_checkpoint
from models.cnn_based_models import ConvNeXtMultiScaleEncoder, FPNDecoder, UNetDecoder
from models.swin_transformer import SwinTransformer, SwinTransformerHierarchical
from models.vision_transformer import VisionTransformer, ViTLayerFusion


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
    pipeline instead of the CNN encoder + FPN/U-Net decoder: VisionTransformer
    (see its docstring) produces a coarse grid_size x grid_size grid of logits
    directly, which is then upsampled to the full H x W the same way the CNN
    path's logits are -- so the output heatmap keeps the same (H, W) shape
    either way. Both pipelines are always built (it's a forward-time switch,
    not a construction-time one), so either can be used from the same instance.

    use_vit_skip_connections=True changes how the patch_token_transformer path
    (above) gets its logits: instead of just the transformer's final layer,
    every layer's own token output is reshaped to a (batch, d_model, grid_size,
    grid_size) map and combined via ViTLayerFusion's learned per-pixel softmax
    gate (see its docstring) before a dedicated 1x1 conv head. A construction-
    time choice (unlike patch_token_transformer), since it decides whether
    vit_skip_fusion/vit_skip_head are even built -- persisted through
    save/load_checkpoint for the same reason as use_unet_decoder.

    use_swin_transformer=True builds SwinTransformer (models/swin_transformer.py,
    shifted-window attention) as self.patch_transformer instead of
    VisionTransformer (global attention). The two are interchangeable: same
    inputs, outputs and key_padding_mask handling -- persisted through
    save/load_checkpoint since their state_dict keys differ.
    """

    def __init__(self, 
                 use_segmentation_channel=False,
                 score_max=10.0, 
                 mask_non_road_tokens=False,
                 spread_alpha=0.5,
                 spread_weight=0.0, #0.1
                 smooth_gamma=1.0, # 5.0
                 smooth_weight=0.0, # 0.2, # 0.2
                 teacher_weight=1.0,
                 teacher_loss="centered_mse",
                 teacher_loss_on_grid=True,
                 use_encoder_decoder=False,
                 use_unet_decoder=False,
                 use_vit_skip_connections=False,
                 use_swin_transformer=False,
                 use_swin_hierarchical=False,
                 use_global_encoder_token=True,
                 load_global_encoder=False,
                 global_encoder_checkpoint="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20261026_182201_vit_backbone/best",
                 train_global_encoder=False,
                 pretrained=True,
                 pretrained_vit=True,
                 pretrained_swin=True,
                 pretrained_swin_hierarchical=True,
                 fpn_channels=256,
                 grid_size=56, 
                 transformer_d_model=256, 
                 transformer_heads=8, 
                 transformer_layers=4):
        super().__init__()
        self.use_encoder_decoder = use_encoder_decoder
        self.use_unet_decoder = use_unet_decoder
        self.use_swin_transformer = use_swin_transformer
        self.use_swin_hierarchical = use_swin_hierarchical
        self.pretrained_vit = pretrained_vit
        self.pretrained_swin = pretrained_swin
        self.pretrained_swin_hierarchical = pretrained_swin_hierarchical
        self.use_segmentation_channel = use_segmentation_channel
        self.score_max = score_max
        self.use_vit_skip_connections = use_vit_skip_connections
        self.mask_non_road_tokens = mask_non_road_tokens
        # anti-flatness term added to the loss (see _spread_loss); 0 disables it
        self.spread_alpha = spread_alpha
        self.spread_weight = spread_weight
        # edge-aware smoothness term added to the loss (see _smoothness_loss); 0 disables it
        self.smooth_gamma = smooth_gamma
        self.smooth_weight = smooth_weight
        # teacher pattern correlation term added to the loss (see _pattern_loss); 0 disables it
        self.teacher_weight = teacher_weight
        # "correlation" (_pattern_loss: the teacher's pattern only), or
        # "centered_mse" / "centered_l1" (_centered_loss: its pattern and
        # contrast; l1 blurs less when edge positions are uncertain)
        if teacher_loss not in ("correlation", "centered_mse", "centered_l1"):
            raise ValueError(f"teacher_loss must be 'correlation', 'centered_mse' or 'centered_l1', got {teacher_loss!r}")
        self.teacher_loss = teacher_loss
        # compare with the teacher at the logit grid's resolution (see
        # _pool_to_grid) instead of full resolution, so small misalignments
        # within a grid cell cost nothing
        self.teacher_loss_on_grid = teacher_loss_on_grid
        self.use_global_encoder_token = use_global_encoder_token
        self.global_encoder_checkpoint = global_encoder_checkpoint
        # VisionTransformer's shape-determining hyperparameters, kept as
        # attributes (like the others above) so save_checkpoint can persist
        # them -- needed for load_checkpoint to reconstruct matching shapes
        self.grid_size = grid_size
        self.transformer_d_model = transformer_d_model
        self.transformer_heads = transformer_heads
        self.transformer_layers = transformer_layers

        in_channels = 4 if use_segmentation_channel else 3
        # pretrained single-frame SnowCoverageEmbeddingRegressor (models/model.py),
        # frozen: provides a global whole-image embedding in forward.
        # load_global_encoder=False (e.g. with precomputed global tokens, see
        # utils/global_tokens.py) leaves it unloaded to save memory; forward
        # then loads it on first use, only if called without a global_token
        self.global_encoder = None
        if use_global_encoder_token and load_global_encoder:
            self.global_encoder = load_global_encoder_model(global_encoder_checkpoint, "cpu")

        if self.use_encoder_decoder:
            if use_swin_hierarchical:
                # pretrained_swin_hierarchical: full torchvision Swin-T weights (see
                # SwinTransformerHierarchical); not downloaded when load_checkpoint
                # rebuilds the model (pretrained=False)
                self.encoder = SwinTransformerHierarchical(
                    in_channels=in_channels, pretrained=pretrained_swin_hierarchical, load_pretrained_weights=pretrained,
                )
            else:
                self.encoder = ConvNeXtMultiScaleEncoder(in_channels=in_channels, pretrained=pretrained)
            if use_unet_decoder:
                self.decoder = UNetDecoder(self.encoder.out_channels, decoder_channels=fpn_channels)
            else:
                self.decoder = FPNDecoder(self.encoder.out_channels, fpn_channels=fpn_channels)
        self.head = nn.Conv2d(fpn_channels, 1, kernel_size=1)

        transformer_kwargs = dict(
            in_channels=in_channels, grid_size=grid_size, d_model=transformer_d_model,
            num_heads=transformer_heads, num_layers=transformer_layers,
        )
        # use_global_encoder_token: global_token conditions the heatmap as a CLS token
        cond_dim = global_encoder_hidden_size(global_encoder_checkpoint) if use_global_encoder_token else None
        if use_swin_transformer:
            # pretrained_swin: torchvision Swin-T stage-1 weights (see SwinTransformer);
            # not downloaded when load_checkpoint rebuilds the model (pretrained=False)
            self.patch_transformer = SwinTransformer(
                **transformer_kwargs, pretrained=pretrained_swin, load_pretrained_weights=pretrained,
                cond_dim=cond_dim,
            )
        else:
            # pretrained_vit: ViT weights from Hugging Face (see VisionTransformer);
            # `pretrained` is False when load_checkpoint rebuilds the model, so
            # the weights aren't downloaded just to be overwritten
            self.patch_transformer = VisionTransformer(
                **transformer_kwargs, pretrained=pretrained_vit, load_pretrained_weights=pretrained,
                cond_dim=cond_dim,
            )
        if use_vit_skip_connections:
            # a pretrained ViT brings its own width/depth, which may differ
            # from transformer_d_model/transformer_layers
            vit_d_model = getattr(self.patch_transformer, "d_model", transformer_d_model)
            vit_layers = getattr(self.patch_transformer, "num_layers", transformer_layers)
            self.vit_skip_fusion = ViTLayerFusion(num_layers=vit_layers, d_model=vit_d_model)
            self.vit_skip_head = nn.Conv2d(vit_d_model, 1, kernel_size=1)

    def train(self, mode=True):
        super().train(mode)
        if self.global_encoder is not None:
            self.global_encoder.eval()  # frozen: stays in eval mode (no dropout) while training
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.global_encoder is not None:
            self.global_encoder.eval()  # frozen: stays in eval mode (no dropout) while training
        return self

    def forward(self, pixel_values, segmentation,
                labels=None,
                mask_image=False,
                teacher_heatmap=None,
                global_token=None,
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

        teacher_heatmap: optional (batch, H, W) heatmap from a teacher
            HeatmapRegressor (precomputed, see utils/teacher_heatmaps.py);
            with teacher_weight > 0, adds the teacher term chosen by
            teacher_loss (see _pattern_loss / _centered_loss).

        patch_token_transformer: if True, use VisionTransformer (a coarse
            grid_size x grid_size patch-token transformer) instead of the CNN
            encoder + FPN/U-Net decoder. Either way the final heatmap is
            upsampled to the same (H, W) as pixel_values.

        Returns (loss, preds, heatmap):
          - heatmap: (batch, H, W) dense snow-level prediction, in [0, score_max]
          - preds: (batch,) heatmap averaged over the segmented (road) area
            only -- 0 for a sample whose mask is entirely empty
          - loss: MSE between preds and labels (+ spread_weight * the
            anti-flatness term, see _spread_loss), or None if labels is None
        """
        height, width = pixel_values.shape[-2:]
        if mask_image:
            pixel_values = pixel_values * segmentation.unsqueeze(1)

        if self.use_segmentation_channel:
            model_input = torch.cat([pixel_values, segmentation.unsqueeze(1)], dim=1)
        else:
            model_input = pixel_values

        if not self.use_global_encoder_token:
            global_token = None
        elif global_token is None:  # not precomputed (see utils/global_tokens.py)
            if self.global_encoder is None:
                self.global_encoder = load_global_encoder_model(self.global_encoder_checkpoint, pixel_values.device)
            # get global encoder output
            with torch.no_grad():
                global_token = self.global_encoder.encode(pixel_values, segmentation)  # (batch, hidden_size), 768 for ViT-B
                #global_pred = self.global_encoder.regressor(global_token).squeeze(-1)  # (batch,) its own snow-level prediction

        if not self.use_encoder_decoder:
            key_padding_mask = None
            if self.mask_non_road_tokens:
                key_padding_mask = _token_padding_mask(segmentation, self.patch_transformer.grid_size)

            if self.use_vit_skip_connections:
                grid = self.patch_transformer.grid_size
                layer_tokens = self.patch_transformer(model_input, return_all_layers=True, key_padding_mask=key_padding_mask, cond=global_token)  # L x (batch, N, d_model)
                layer_maps = [
                    tok.transpose(1, 2).reshape(tok.shape[0], -1, grid, grid)  # (batch, d_model, grid, grid)
                    for tok in layer_tokens
                ]
                fused = self.vit_skip_fusion(layer_maps)  # (batch, d_model, grid, grid)
                logits = self.vit_skip_head(fused)  # (batch, 1, grid, grid)
            else:
                logits = self.patch_transformer(model_input, key_padding_mask=key_padding_mask, cond=global_token)  # (batch, 1, grid_size, grid_size)

        elif self.use_encoder_decoder:
            if self.use_swin_hierarchical:
                # first Swin stage is a (height/4) x (width/4) token grid
                key_padding_mask = _token_padding_mask(segmentation, height // 4) if self.mask_non_road_tokens else None
                features = self.encoder(model_input, key_padding_mask=key_padding_mask)
            else:
                features = self.encoder(model_input)
            decoded = self.decoder(features)
            logits = self.head(decoded)
        grid_logits = logits  # before upsampling, for _smoothness_loss
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        heatmap = torch.sigmoid(logits).squeeze(1) * self.score_max  # (batch, H, W)

        # average over the segmented area only; pixels outside the mask don't
        # contribute (and never get a direct gradient from this loss)
        preds = (heatmap * segmentation).sum(dim=(1, 2)) / segmentation.sum(dim=(1, 2)).clamp(min=1e-6)

        loss = None
        if labels is not None:
            loss = F.mse_loss(preds, labels)
            # loss = F.huber_loss(preds, labels, delta=1.0)
            if self.spread_weight > 0:
                spread_loss = _spread_loss(heatmap, preds, segmentation, labels, self.score_max, self.spread_alpha)
                loss = loss + self.spread_weight * spread_loss
            if self.smooth_weight > 0:
                grid_heatmap = torch.sigmoid(grid_logits).squeeze(1) * self.score_max
                smooth_loss = _smoothness_loss(grid_heatmap, pixel_values, segmentation, self.score_max, self.smooth_gamma)
                loss = loss + self.smooth_weight * smooth_loss
            if self.teacher_weight > 0 and teacher_heatmap is not None:
                student, teacher, road = heatmap, teacher_heatmap, segmentation
                if self.teacher_loss_on_grid:
                    student, teacher, road = _pool_to_grid(heatmap, teacher_heatmap, segmentation, grid_logits.shape[-2:])
                if self.teacher_loss == "correlation":
                    teacher_loss = _pattern_loss(student, teacher, road, labels, self.score_max)
                else:
                    teacher_loss = _centered_loss(student, teacher, road, labels, self.score_max,
                                                  squared=self.teacher_loss == "centered_mse")
                loss = loss + self.teacher_weight * teacher_loss
        return loss, preds, heatmap


def load_global_encoder_model(global_encoder_checkpoint, device):
    """HeatmapRegressor's frozen global encoder (eval mode), a
    SnowCoverageEmbeddingRegressor loaded from `global_encoder_checkpoint`."""
    global_encoder, _ = load_regressor_checkpoint(SimpleNamespace(encoder_only=True), global_encoder_checkpoint, device)
    global_encoder.requires_grad_(False)
    global_encoder.eval()
    return global_encoder


def global_encoder_hidden_size(global_encoder_checkpoint):
    """Size of the global encoder's token, without building the encoder (its
    weights are only read on CPU, then freed)."""
    backbone_name = torch.load(Path(global_encoder_checkpoint) / "model.pt", map_location="cpu", weights_only=True)["backbone_name"]
    config = AutoConfig.from_pretrained(backbone_name)
    return config.hidden_size if hasattr(config, "hidden_size") else config.hidden_sizes[-1]


def _token_padding_mask(segmentation, grid):
    """(batch, H, W) road mask -> (batch, grid^2) bool key_padding_mask, True
    for tokens to ignore. A token is kept if any of its patch's pixels is on
    the road; a sample with no road at all keeps every token (an all-masked
    row would make the attention softmax NaN)."""
    patch = segmentation.shape[-2] // grid
    coverage = F.avg_pool2d(segmentation.unsqueeze(1), kernel_size=patch, stride=patch).flatten(1)  # (batch, N)
    key_padding_mask = coverage <= 0
    key_padding_mask[key_padding_mask.all(dim=1)] = False
    return key_padding_mask


def _spread_loss(heatmap, preds, segmentation, labels, score_max, alpha):
    """Hinge penalty on heatmaps that are too flat over the road.

    With values in [0, score_max] and road mean y, the largest possible std
    over the road is sqrt(y * (score_max - y)) -- a perfectly binary map, a
    fraction y / score_max of the road at score_max and the rest at 0 (e.g.
    5 for y=5, 0 for y=0 or y=score_max). The target is alpha times that,
    and only stds *below* the target are penalized (squared hinge): more
    varied heatmaps cost nothing, and labels 0 / score_max are never
    penalized."""
    n_road = segmentation.sum(dim=(1, 2)).clamp(min=1e-6)
    var = ((heatmap - preds[:, None, None]) ** 2 * segmentation).sum(dim=(1, 2)) / n_road
    std = var.clamp(min=1e-6).sqrt()  # (batch,) heatmap std over the road
    target_std = alpha * (labels * (score_max - labels)).clamp(min=0).sqrt()
    return F.relu(target_std - std).pow(2).mean()


def _smoothness_loss(heatmap, pixel_values, segmentation, score_max, gamma):
    """Edge-aware smoothness: differences between neighboring heatmap values
    are penalized, weighted by exp(-gamma * |image difference|) -- so the
    heatmap may change across image edges (a snow patch's border, a tire
    track) but should stay smooth where the image is uniform. Says nothing
    about which side of an edge is snowier, and a flat heatmap scores 0, so
    it's meant to be paired with _spread_loss.

    heatmap: (batch, h, w) at the logit grid's own resolution (e.g. 28x28 for
    the ViT path) -- pixel_values (batch, 3, H, W) and segmentation (batch, H,
    W) are average-pooled down to it, since an upsampled heatmap can't hold
    finer detail anyway. Only neighbor pairs with both cells on the road
    count. pixel_values are ImageNet-normalized, so |image difference| is
    roughly 4x what it would be in [0, 1] -- gamma=1 here is about gamma=4
    on [0, 1] images."""
    size = heatmap.shape[-2:]
    image = F.adaptive_avg_pool2d(pixel_values, size)  # (batch, 3, h, w)
    road = (F.adaptive_avg_pool2d(segmentation.unsqueeze(1), size).squeeze(1) > 0).float()  # (batch, h, w)
    heatmap = heatmap / score_max  # [0, 1], so the term doesn't scale with score_max

    dx_h = (heatmap[:, :, 1:] - heatmap[:, :, :-1]).abs()
    dx_i = (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean(dim=1)
    dx_road = road[:, :, 1:] * road[:, :, :-1]
    dy_h = (heatmap[:, 1:] - heatmap[:, :-1]).abs()
    dy_i = (image[:, :, 1:] - image[:, :, :-1]).abs().mean(dim=1)
    dy_road = road[:, 1:] * road[:, :-1]

    total = (dx_h * torch.exp(-gamma * dx_i) * dx_road).sum() + (dy_h * torch.exp(-gamma * dy_i) * dy_road).sum()
    return total / (dx_road.sum() + dy_road.sum()).clamp(min=1)


def _pattern_loss(heatmap, teacher_heatmap, segmentation, labels, score_max):
    """1 - Pearson correlation between the heatmap and the teacher's heatmap
    over the road, averaged over the batch. Correlation ignores mean and
    scale, so it only transfers the teacher's spatial pattern (where the snow
    is); the overall level still comes from the MSE term, and the amount of
    contrast from _spread_loss.

    Skipped (not counted in the mean) for samples labeled 0 or score_max,
    whose correct heatmap is flat, for samples with fewer than 2 road pixels,
    and for samples whose teacher heatmap is flat over the road (correlation
    undefined). Returns 0 (with a grad_fn) if no sample qualifies."""
    s, t, n_road = _road_centered(heatmap, teacher_heatmap, segmentation)
    s_norm = s.pow(2).sum(dim=(1, 2)).clamp(min=1e-12).sqrt()
    t_norm = t.pow(2).sum(dim=(1, 2)).sqrt()
    corr = (s * t).sum(dim=(1, 2)) / (s_norm * t_norm.clamp(min=1e-6))  # (batch,)

    valid = (labels > 0) & (labels < score_max) & (n_road >= 2) & (t_norm > 1e-6)
    if not valid.any():
        return heatmap.sum() * 0
    return (1 - corr[valid]).mean()


def _centered_loss(heatmap, teacher_heatmap, segmentation, labels, score_max, squared=True):
    """Squared (squared=True, "centered_mse") or absolute ("centered_l1")
    error over the road between the heatmap's and the teacher's deviations
    from their own road means, averaged over the batch. Each map's mean is
    subtracted, so the overall level stays free (it comes from the MSE term,
    not the teacher), but unlike _pattern_loss the size of the deviations
    counts: a faint copy of the teacher's pattern is penalized, so its
    contrast is transferred too.

    Squared error blurs edges whose exact position the student is unsure
    of: a sharp edge a few pixels off is wrong by the full step on those
    pixels, so a soft ramp costs less (the "double penalty"). Absolute error
    charges the step once rather than squared, so committing to a sharp edge
    is much cheaper. In heatmap units (squared for "centered_mse", like the
    main MSE).

    Skipped for samples labeled 0 or score_max (whose correct heatmap is
    flat) and samples with fewer than 2 road pixels. Returns 0 (with a
    grad_fn) if no sample qualifies."""
    s, t, n_road = _road_centered(heatmap, teacher_heatmap, segmentation)
    error = (s - t).pow(2) if squared else (s - t).abs()
    error = error.sum(dim=(1, 2)) / n_road.clamp(min=1)  # (batch,)

    valid = (labels > 0) & (labels < score_max) & (n_road >= 2)
    if not valid.any():
        return heatmap.sum() * 0
    return error[valid].mean()


def _pool_to_grid(heatmap, teacher_heatmap, segmentation, size):
    """Both (batch, H, W) heatmaps averaged over the road within each cell of
    a `size` grid (off-road pixels don't leak in), plus the (batch, h, w)
    fraction of each cell on the road -- cells with any road count as road
    for the teacher losses."""
    road = F.adaptive_avg_pool2d(segmentation.unsqueeze(1), size)  # (batch, 1, h, w)
    pooled = [
        (F.adaptive_avg_pool2d((x * segmentation).unsqueeze(1), size) / road.clamp(min=1e-6)).squeeze(1)
        for x in (heatmap, teacher_heatmap)
    ]
    return pooled[0], pooled[1], road.squeeze(1)


def _road_centered(heatmap, teacher_heatmap, segmentation):
    """Both heatmaps minus their own mean over the road, zeroed off the
    road, plus the road pixel count per sample (batch,)."""
    road = (segmentation > 0).float()
    n_road = road.sum(dim=(1, 2))
    centered = []
    for x in (heatmap, teacher_heatmap):
        mean = (x * road).sum(dim=(1, 2), keepdim=True) / n_road.clamp(min=1)[:, None, None]
        centered.append((x - mean) * road)
    return centered[0], centered[1], n_road


def save_checkpoint(model, image_processor, path):
    """Save model weights (state_dict) and the image processor to `path`,
    mirroring model.py's save_checkpoint for SnowCoverageRegressor."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "use_segmentation_channel": model.use_segmentation_channel,
        "score_max": model.score_max,
        "use_unet_decoder": model.use_unet_decoder,
        "use_vit_skip_connections": model.use_vit_skip_connections,
        "mask_non_road_tokens": model.mask_non_road_tokens,
        "spread_alpha": model.spread_alpha,
        "spread_weight": model.spread_weight,
        "smooth_gamma": model.smooth_gamma,
        "smooth_weight": model.smooth_weight,
        "teacher_weight": model.teacher_weight,
        "teacher_loss": model.teacher_loss,
        "teacher_loss_on_grid": model.teacher_loss_on_grid,
        "use_swin_transformer": model.use_swin_transformer,
        "use_swin_hierarchical": model.use_swin_hierarchical,
        "pretrained_vit": model.pretrained_vit,
        "pretrained_swin": model.pretrained_swin,
        "pretrained_swin_hierarchical": model.pretrained_swin_hierarchical,
        "use_global_encoder_token": model.use_global_encoder_token,
        "global_encoder_checkpoint": model.global_encoder_checkpoint,
        "use_global_encoder_token": model.use_global_encoder_token,
        "global_encoder_checkpoint": model.global_encoder_checkpoint,
        "use_encoder_decoder": model.use_encoder_decoder,
        "grid_size": model.grid_size,
        "transformer_d_model": model.transformer_d_model,
        "transformer_heads": model.transformer_heads,
        "transformer_layers": model.transformer_layers,
        # the frozen global encoder is left out: it's exactly global_encoder_checkpoint
        "state_dict": {k: v for k, v in model.state_dict().items() if not k.startswith("global_encoder.")},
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
        use_vit_skip_connections=checkpoint.get("use_vit_skip_connections", True),
        # False for checkpoints saved before this option existed (trained without it)
        mask_non_road_tokens=checkpoint.get("mask_non_road_tokens", False),
        spread_alpha=checkpoint.get("spread_alpha", 0.5),
        spread_weight=checkpoint.get("spread_weight", 0.0),
        smooth_gamma=checkpoint.get("smooth_gamma", 1.0),
        smooth_weight=checkpoint.get("smooth_weight", 0.0),
        teacher_weight=checkpoint.get("teacher_weight", 0.0),
        teacher_loss=checkpoint.get("teacher_loss", "correlation"),
        teacher_loss_on_grid=checkpoint.get("teacher_loss_on_grid", False),
        use_swin_transformer=checkpoint.get("use_swin_transformer", False),
        use_swin_hierarchical=checkpoint.get("use_swin_hierarchical", False),
        pretrained_vit=checkpoint.get("pretrained_vit", False),
        pretrained_swin=checkpoint.get("pretrained_swin", False),
        pretrained_swin_hierarchical=checkpoint.get("pretrained_swin_hierarchical", False),
        use_global_encoder_token=checkpoint.get("use_global_encoder_token", False),
        global_encoder_checkpoint=checkpoint.get("global_encoder_checkpoint"),
        use_encoder_decoder=checkpoint.get("use_encoder_decoder", False),
        grid_size=checkpoint.get("grid_size", 8),
        transformer_d_model=checkpoint.get("transformer_d_model", 256),
        transformer_heads=checkpoint.get("transformer_heads", 8),
        transformer_layers=checkpoint.get("transformer_layers", 4),
        pretrained=False,  # weights come from the checkpoint's state_dict instead
        load_global_encoder=False,  # loaded on first use, from global_encoder_checkpoint
    )
    # older checkpoints still hold a copy of the frozen global encoder
    model.load_state_dict({k: v for k, v in checkpoint["state_dict"].items() if not k.startswith("global_encoder.")})
    model.to(device)
    image_processor = AutoImageProcessor.from_pretrained(path)
    return model, image_processor

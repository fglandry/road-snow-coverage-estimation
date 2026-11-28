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

import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoImageProcessor

from models.model import load_checkpoint as load_regressor_checkpoint
from models.model import load_checkpoint as load_regressor_checkpoint
from models.cnn_based_models import ConvNeXtMultiScaleEncoder, FPNDecoder, ImageGuidedUpsampler, UNetDecoder
from models.swin_transformer import SwinTransformer, SwinTransformerHierarchical
from models.vision_transformer import VisionTransformer, VisionTransformerWindowed, ViTLayerFusion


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

    use_windowed_vit=True (when use_swin_transformer is False) builds
    VisionTransformerWindowed instead of VisionTransformer: same weights and
    pretrained loading, but each token only attends to the tokens within
    window_radius of it on the grid (plus the global_token CLS token) --
    persisted through save/load_checkpoint (same state_dict keys, but it
    changes what the model computes).

    use_excel=True replaces both pipelines with ExCEL (models/excel, CVPR
    2025): a frozen CLIP ViT-B/16 whose 12 layers of patch tokens are fused
    by ExCEL's trainable LVC head (SegFormerHead + 3-layer transformer
    decoder) into snow/background logits on an (excel_img_size/16)^2 grid;
    the heatmap logit is snow minus background (so sigmoid gives ExCEL's
    two-class softmax probability of snow). RGB only (no segmentation
    channel). The global token, if any, is added to the fused features
    through a zero-initialized projection. pixel_values are re-normalized
    from excel_input_mean/std (the image processor's) to CLIP's. The frozen
    CLIP weights aren't saved in checkpoints (reloaded from ~/.cache/clip).
    With use_encoder_decoder=True as well, ExCEL's coarse logits are brought
    to the full input resolution by ImageGuidedUpsampler (a learned,
    image-guided U-Net upsampler, see its docstring) instead of plain bilinear
    interpolation; its residual head starts at zero, so an untrained
    upsampler gives exactly the bilinear result.

    use_full_excel=True (with use_excel) makes the heatmap ExCEL's own CAM
    for "snow": TSE-enriched text against SVC (CLIP surgery) patch features,
    with the surgery attention recalibrated by the LVC head's features
    (ExCEL's forward(img, ex_feats=...), as ExCEL_model.lam(calibrated=True)).
    The CAM is min-max normalized per image and carries no gradient (ExCEL
    detaches it), so a learned per-image calibration turns it into logits:
    softplus(a) * cam + b, with (a, b) predicted from the pooled LVC features
    (which hold the global token, if any) -- the CAM gives the shape, (a, b)
    the level. The LVC head, which the CAM can't train, gets an auxiliary
    loss instead: excel_lvc_weight * MSE of its own snow-minus-background
    heatmap's road mean against the labels. One extra frozen CLIP pass per
    call (the recalibrated one). use_full_excel=False leaves use_excel as is.
    """

    def __init__(self, 
                 use_segmentation_channel=False,
                 score_max=10.0, 
                 mask_non_road_tokens=False,
                 spread_alpha=0.5,
                 spread_weight=0.0, #0.1
                 smooth_gamma=1.0, # 5.0
                 smooth_weight=0.0, # 0.2, # 0.2
                 teacher_structural_weight=1.0, # 1.0
                 teacher_structural_loss="centered_mse",
                 teacher_structural_loss_on_grid=True,
                 teacher_coarse_weight=1.0,
                 teacher_mse_weight=1.0,
                 use_encoder_decoder=True,
                 # use_encoder_decoder: output on the grid_size grid (avg-pooled from the decoder's
                 # stride-4 grid, or learned-upsampled above it); False: the decoder's own grid
                 encoder_decoder_use_grid_size=True,
                 use_unet_decoder=False,
                 use_vit_skip_connections=False,
                 use_swin_transformer=True,
                 use_swin_hierarchical=True,
                 use_excel=False,
                 use_full_excel=False,  # heatmap = ExCEL's LVC-calibrated CAM (see the docstring); needs use_excel
                 excel_img_size=448, #448,  # input side for ExCEL (multiple of 16); None: the input's own size
                 excel_input_mean=(0.5, 0.5, 0.5),  # pixel_values' normalization (the image processor's)
                 excel_input_std=(0.5, 0.5, 0.5),
                 excel_lvc_weight=1.0,  # use_full_excel: weight of the LVC head's auxiliary label loss
                 use_windowed_vit=False,
                 window_radius=8,
                 use_global_encoder_token=True,
                 oracle_global_token=False,
                 load_global_encoder=False,
                 global_encoder_checkpoint="/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20261026_182201_vit_backbone/best",
                 train_global_encoder=False,
                 pretrained=True,
                 pretrained_vit=True,
                 pretrained_swin=False,
                 pretrained_swin_hierarchical=True,
                 fpn_channels=256,
                 grid_size=224, # 224
                 transformer_d_model=256, 
                 transformer_heads=8, 
                 transformer_layers=4):
        super().__init__()
        self.use_encoder_decoder = use_encoder_decoder
        self.encoder_decoder_use_grid_size = encoder_decoder_use_grid_size
        self.encoder_upsampler = None
        self.use_excel = use_excel
        self.excel_img_size = excel_img_size
        self.excel_input_mean = tuple(excel_input_mean)
        self.excel_input_std = tuple(excel_input_std)
        if use_excel and use_segmentation_channel:
            raise ValueError("use_excel takes RGB only: set use_segmentation_channel=False")
        if use_full_excel and not use_excel:
            raise ValueError("use_full_excel builds on ExCEL: set use_excel=True")
        self.use_full_excel = use_full_excel
        self.excel_lvc_weight = excel_lvc_weight
        self.use_unet_decoder = use_unet_decoder
        self.use_swin_transformer = use_swin_transformer
        self.use_swin_hierarchical = use_swin_hierarchical
        self.use_windowed_vit = use_windowed_vit
        self.window_radius = window_radius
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
        self.teacher_structural_weight = teacher_structural_weight
        # "correlation" (_pattern_loss: the teacher's pattern only), or
        # "centered_mse" / "centered_l1" (_centered_loss: its pattern and
        # contrast; l1 blurs less when edge positions are uncertain)
        if teacher_structural_loss not in ("correlation", "centered_mse", "centered_l1"):
            raise ValueError(f"teacher_structural_loss must be 'correlation', 'centered_mse' or 'centered_l1', got {teacher_structural_loss!r}")
        self.teacher_structural_loss = teacher_structural_loss
        # compare with the teacher at the coarser of the student's and the
        # teacher's logit grids (see _pool_to_grid) instead of full resolution,
        # so small misalignments within a grid cell cost nothing, and a coarser
        # teacher's upsampling blur isn't copied
        self.teacher_structural_loss_on_grid = teacher_structural_loss_on_grid
        # teacher cell consistency term added to the loss (see _cell_loss); 0 disables it
        self.teacher_coarse_weight = teacher_coarse_weight
        # same term as teacher_coarse_weight's, for train.py's --teacher, but on
        # the student's own grid (see forward's teacher_heatmap); 0 disables it
        self.teacher_mse_weight = teacher_mse_weight
        # the teacher's (h, w) logit grid, set by train.py from the teacher
        # heatmap cache (see utils/teacher_heatmaps.py); None: unknown, so
        # teacher_structural_loss_on_grid uses the student's grid only
        self.teacher_structural_grid_shape = None
        # same, for the coarse teacher of the cell consistency term (train.py's --teacher-coarse)
        self.teacher_coarse_grid_shape = None
        # and for --teacher's: only checked against the student's grid
        self.teacher_grid_shape = None
        # (h, w) of the last forward's logit grid, before upsampling (read by
        # utils/teacher_heatmaps.py when this model is a teacher)
        self.grid_shape = None
        # set by train.py (--teacher-trust-tau): trust --teacher less on images
        # where its road average misses the label; None weights all images equally
        self.teacher_trust_tau = None
        self._warned_teacher_grid = False
        self.use_global_encoder_token = use_global_encoder_token
        # oracle (upper-bound) setting: the conditioning token is an MLP of the
        # ground-truth snow level instead of the global encoder's token, so
        # forward always needs `labels`; the global encoder is never used
        self.oracle_global_token = oracle_global_token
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
        if use_global_encoder_token and load_global_encoder and not oracle_global_token:
            self.global_encoder = load_global_encoder_model(global_encoder_checkpoint, "cpu")

        # use_global_encoder_token: global_token conditions the heatmap as a CLS token
        if oracle_global_token:
            cond_dim = ORACLE_TOKEN_DIM
            self.oracle_mlp = nn.Sequential(nn.Linear(1, 256), nn.GELU(), nn.Linear(256, cond_dim))
        else:
            cond_dim = global_encoder_hidden_size(global_encoder_checkpoint) if use_global_encoder_token else None
        if self.use_excel:
            # imported here: it loads CLIP's tokenizer and sklearn, only needed with ExCEL
            from models.excel import build_road_snow_excel
            self.excel = build_road_snow_excel(img_size=excel_img_size or 224, device="cpu")
            self.excel_cond_proj = None
            if cond_dim is not None:
                # zero init: the global token starts with no influence (like the ViT's cond_proj)
                self.excel_cond_proj = nn.Linear(cond_dim, self.excel.embedding_dim)
                nn.init.zeros_(self.excel_cond_proj.weight)
                nn.init.zeros_(self.excel_cond_proj.bias)
            # use_encoder_decoder: learned image-guided upsampling of ExCEL's grid to the input size
            self.excel_upsampler = (ImageGuidedUpsampler(self.excel.embedding_dim, image_channels=3)
                                    if use_encoder_decoder else None)
            if use_full_excel:
                # per-image CAM calibration (a, b) from the pooled LVC features; zero weight:
                # starts at softplus(a) = 4, b = -2, i.e. heatmap 0.12..0.88 * score_max over the CAM
                self.excel_cam_calib = nn.Linear(self.excel.embedding_dim, 2)
                nn.init.zeros_(self.excel_cam_calib.weight)
                with torch.no_grad():
                    self.excel_cam_calib.bias.copy_(torch.tensor([math.log(math.expm1(4.0)), -2.0]))
        elif self.use_encoder_decoder:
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
            # the decoder stops at stride 4 (56x56 at 224): finer grids need learned upsampling,
            # guided by image skips at strides 4, 2 and 1
            if encoder_decoder_use_grid_size and grid_size > 224 // 4:
                self.encoder_upsampler = ImageGuidedUpsampler(fpn_channels, image_channels=3, skip_channels=(32, 32, 64))
        self.head = nn.Conv2d(fpn_channels, 1, kernel_size=1)

        transformer_kwargs = dict(
            in_channels=in_channels, grid_size=grid_size, d_model=transformer_d_model,
            num_heads=transformer_heads, num_layers=transformer_layers,
        )
        if not use_excel:  # ExCEL replaces the patch transformer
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
                # the weights aren't downloaded just to be overwritten.
                # use_windowed_vit: local attention within window_radius (see VisionTransformerWindowed)
                vit_kwargs = dict(window_radius=window_radius) if use_windowed_vit else {}
                vit_class = VisionTransformerWindowed if use_windowed_vit else VisionTransformer
                self.patch_transformer = vit_class(
                    **transformer_kwargs, **vit_kwargs, pretrained=pretrained_vit, load_pretrained_weights=pretrained,
                    cond_dim=cond_dim,
                )
        if use_vit_skip_connections and not use_excel:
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
                teacher_structural_heatmap=None,
                teacher_coarse_heatmap=None,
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

        teacher_structural_heatmap: optional (batch, H, W) heatmap from a teacher
            HeatmapRegressor (precomputed, see utils/teacher_heatmaps.py);
            with teacher_structural_weight > 0, adds the teacher term chosen by
            teacher_structural_loss (see _pattern_loss / _centered_loss), and with
            teacher_coarse_weight > 0 the cell consistency term (see _cell_loss).

        teacher_coarse_heatmap: optional (batch, H, W) heatmap from a second
            teacher (precomputed the same way), used instead of
            teacher_structural_heatmap by the cell consistency term.

        teacher_heatmap: optional (batch, H, W) heatmap from a third teacher
            (precomputed the same way), meant to share the student's grid;
            with teacher_mse_weight > 0, adds the cell consistency term (see
            _cell_loss) against it on the student's own grid.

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

        if self.oracle_global_token:
            if labels is None:
                raise ValueError("oracle_global_token: forward needs `labels` (the ground-truth snow level)")
            global_token = self.oracle_mlp((labels / self.score_max).unsqueeze(-1).to(pixel_values.dtype))  # (batch, cond_dim)
        elif not self.use_global_encoder_token:
            global_token = None
        elif global_token is None:  # not precomputed (see utils/global_tokens.py)
            if self.global_encoder is None:
                self.global_encoder = load_global_encoder_model(self.global_encoder_checkpoint, pixel_values.device)
            # get global encoder output
            with torch.no_grad():
                global_token = self.global_encoder.encode(pixel_values, segmentation)  # (batch, hidden_size), 768 for ViT-B
                #global_pred = self.global_encoder.regressor(global_token).squeeze(-1)  # (batch,) its own snow-level prediction

        if self.use_excel:
            logits = self._excel_logits(pixel_values, global_token)  # (batch, 1, side/16, side/16), or (batch, 1, H, W) with the upsampler

        elif not self.use_encoder_decoder:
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
            logits = self.head(decoded)  # (batch, 1, height/4, width/4)
            if self.encoder_decoder_use_grid_size:
                if self.encoder_upsampler is not None:  # grid_size > height/4
                    logits = self.encoder_upsampler(decoded, logits, pixel_values)  # (batch, 1, height, width)
                if logits.shape[-1] > self.grid_size:  # e.g. 56 -> 7, or 224 -> 112
                    logits = F.adaptive_avg_pool2d(logits, self.grid_size)
        grid_logits = logits  # before upsampling, for _smoothness_loss
        self.grid_shape = tuple(grid_logits.shape[-2:])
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
            if self.teacher_structural_weight > 0 and teacher_structural_heatmap is not None:
                student, teacher, road = heatmap, teacher_structural_heatmap, segmentation
                if self.teacher_structural_loss_on_grid:
                    # the teacher's heatmap holds no detail finer than its own grid
                    size = self.grid_shape
                    if self.teacher_structural_grid_shape is not None:
                        size = tuple(min(s, t) for s, t in zip(size, self.teacher_structural_grid_shape))
                    student, teacher, road = _pool_to_grid(heatmap, teacher_structural_heatmap, segmentation, size)
                if self.teacher_structural_loss == "correlation":
                    structural_loss = _pattern_loss(student, teacher, road, labels, self.score_max)
                else:
                    structural_loss = _centered_loss(student, teacher, road, labels, self.score_max,
                                                     squared=self.teacher_structural_loss == "centered_mse")
                loss = loss + self.teacher_structural_weight * structural_loss
            # the coarse teacher if given, otherwise the structural one
            #if teacher_coarse_heatmap is not None:
            coarse_teacher, coarse_grid_shape = teacher_coarse_heatmap, self.teacher_coarse_grid_shape
            #else:
            #    coarse_teacher, coarse_grid_shape = teacher_structural_heatmap, self.teacher_structural_grid_shape
            if self.teacher_coarse_weight > 0 and coarse_teacher is not None:
                # on the teacher's own grid: each cell is one teacher token
                size = coarse_grid_shape if coarse_grid_shape is not None else self.grid_shape
                student, teacher, road = _pool_to_grid(heatmap, coarse_teacher, segmentation, size)
                loss = loss + self.teacher_coarse_weight * _cell_loss(student, teacher, road)
            if self.teacher_mse_weight > 0 and teacher_heatmap is not None:
                if self.teacher_grid_shape is not None and self.teacher_grid_shape != self.grid_shape and not self._warned_teacher_grid:
                    warnings.warn(f"--teacher's grid {self.teacher_grid_shape} differs from the student's {self.grid_shape}; "
                                  f"comparing on the student's grid anyway")
                    self._warned_teacher_grid = True
                # on the student's own grid: each cell is one student token
                student, teacher, road = _pool_to_grid(heatmap, teacher_heatmap, segmentation, self.grid_shape)
                sample_weight = None
                if self.teacher_trust_tau is not None:
                    teacher_preds = (teacher_heatmap * segmentation).sum(dim=(1, 2)) / segmentation.sum(dim=(1, 2)).clamp(min=1e-6)
                    sample_weight = torch.exp(-(teacher_preds - labels).abs() / self.teacher_trust_tau)
                loss = loss + self.teacher_mse_weight * _cell_loss(student, teacher, road, sample_weight)
            if self.use_full_excel and self.excel_lvc_weight > 0:
                # the LVC head can't learn through the (detached) CAM: its own heatmap's level
                lvc_logits = F.interpolate(self._excel_lvc_logits, size=(height, width), mode="bilinear", align_corners=False)
                lvc_heatmap = torch.sigmoid(lvc_logits).squeeze(1) * self.score_max
                lvc_preds = (lvc_heatmap * segmentation).sum(dim=(1, 2)) / segmentation.sum(dim=(1, 2)).clamp(min=1e-6)
                loss = loss + self.excel_lvc_weight * F.mse_loss(lvc_preds, labels)
        return loss, preds, heatmap


    def _excel_logits(self, pixel_values, global_token=None):
        """use_excel's logits: (batch, 1, s/16, s/16), s = excel_img_size or
        the input side. pixel_values (normalized with excel_input_mean/std)
        -> CLIP normalization -> frozen CLIP + ExCEL's LVC head, with the
        global token added to the fused features; snow minus background logit.
        With excel_upsampler (use_encoder_decoder): (batch, 1, H, W), the
        input's own size, upsampled with the decoder's features and the image."""
        from models.excel import CLIP_MEAN, CLIP_STD
        to_tensor = lambda values: torch.tensor(values, device=pixel_values.device, dtype=pixel_values.dtype).view(1, -1, 1, 1)
        image = pixel_values * to_tensor(self.excel_input_std) + to_tensor(self.excel_input_mean)  # [0, 1]
        image = (image - to_tensor(CLIP_MEAN)) / to_tensor(CLIP_STD)
        if self.excel_img_size is not None and tuple(image.shape[-2:]) != (self.excel_img_size,) * 2:
            image = F.interpolate(image, size=(self.excel_img_size,) * 2, mode="bilinear", align_corners=False)
        if image.shape[-2] % 16 or image.shape[-1] % 16:
            raise ValueError(f"use_excel: input side must be a multiple of 16, got {tuple(image.shape[-2:])} (set excel_img_size)")
        features = self.excel.fused_features(image)  # (batch, embedding_dim, s/16, s/16)
        if self.excel_cond_proj is not None and global_token is not None:
            features = features + self.excel_cond_proj(global_token.to(features.dtype))[:, :, None, None]
        if self.use_full_excel:
            return self._full_excel_logits(image, features, pixel_values)
        if self.excel_upsampler is None:
            seg, _ = self.excel.decoder(features)  # (batch, 2, s/16, s/16): background, snow
            return seg[:, 1:2] - seg[:, 0:1]
        # as self.excel.decoder(features), keeping the features before its 1x1 prediction
        b, c, h, w = features.shape
        tokens, _ = self.excel.decoder.transformer(features.reshape(b, c, h * w).permute(2, 0, 1))
        decoded = tokens.permute(1, 2, 0).reshape(b, c, h, w)
        seg = self.excel.decoder.linear_pred(decoded)  # (batch, 2, s/16, s/16): background, snow
        return self.excel_upsampler(decoded, seg[:, 1:2] - seg[:, 0:1], pixel_values)  # (batch, 1, H, W)

    def _full_excel_logits(self, image, features, pixel_values):
        """use_full_excel's logits from _excel_logits' CLIP-normalized `image`
        and LVC `features`: ExCEL's LVC-calibrated CAM, calibrated per image
        (see the class docstring); (batch, 1, s/16, s/16), or (batch, 1, H, W)
        with excel_upsampler. Keeps the LVC head's own logit in
        self._excel_lvc_logits for forward's auxiliary loss."""
        b, c, h, w = features.shape
        # ExCEL's calibrated attribute map (TSE text x SVC features), detached by ExCEL itself
        with torch.no_grad():  # no gradient reaches it anyway: no need to keep the frozen pass's activations
            cam = self.excel(image, ex_feats=features.detach())  # (batch, h*w, 1), min-max [0, 1]
        cam = cam.permute(0, 2, 1).reshape(b, 1, h, w).to(features.dtype)
        scale, shift = self.excel_cam_calib(features.mean(dim=(2, 3))).unbind(-1)
        logits = F.softplus(scale)[:, None, None, None] * cam + shift[:, None, None, None]
        # the LVC head's own snow-minus-background logit, as in the use_excel path
        tokens, _ = self.excel.decoder.transformer(features.reshape(b, c, h * w).permute(2, 0, 1))
        decoded = tokens.permute(1, 2, 0).reshape(b, c, h, w)
        seg = self.excel.decoder.linear_pred(decoded)  # (batch, 2, s/16, s/16): background, snow
        self._excel_lvc_logits = seg[:, 1:2] - seg[:, 0:1]
        if self.excel_upsampler is not None:
            return self.excel_upsampler(decoded, logits, pixel_values)  # (batch, 1, H, W)
        return logits


# size of oracle_global_token's conditioning token (that of a ViT-B global encoder's)
ORACLE_TOKEN_DIM = 768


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


def _cell_loss(student, teacher, road, sample_weight=None):
    """Squared error between the student's and the teacher's road-averaged
    snow level in each cell of the teacher's grid (from _pool_to_grid), each
    cell weighted by its road fraction, averaged over the batch. Unlike
    _centered_loss the levels themselves are compared, not deviations from
    the mean: the student's heatmap, summed over the road pixels of a teacher
    cell, must equal the teacher's value there times that pixel count --
    however it's distributed inside the cell. Weighting by road fraction
    keeps cells with a sliver of road (a noisy average over a few pixels)
    from counting as much as cells full of road, and makes the error the
    per-road-pixel mean, like the main MSE. Samples without road are skipped;
    returns 0 (with a grad_fn) if none has road. `sample_weight` (batch,)
    optionally scales each sample's error."""
    road_total = road.sum(dim=(1, 2))
    error = ((student - teacher).pow(2) * road).sum(dim=(1, 2)) / road_total.clamp(min=1e-6)  # (batch,)
    if sample_weight is not None:
        error = error * sample_weight
    valid = road_total > 0
    if not valid.any():
        return student.sum() * 0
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


# frozen submodules left out of checkpoints (rebuilt from their own sources)
FROZEN_PREFIXES = ("global_encoder.", "excel.encoder.")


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
        "teacher_structural_weight": model.teacher_structural_weight,
        "teacher_structural_loss": model.teacher_structural_loss,
        "teacher_structural_loss_on_grid": model.teacher_structural_loss_on_grid,
        "teacher_coarse_weight": model.teacher_coarse_weight,
        "teacher_mse_weight": model.teacher_mse_weight,
        "use_swin_transformer": model.use_swin_transformer,
        "use_swin_hierarchical": model.use_swin_hierarchical,
        "use_windowed_vit": model.use_windowed_vit,
        "window_radius": model.window_radius,
        "pretrained_vit": model.pretrained_vit,
        "pretrained_swin": model.pretrained_swin,
        "pretrained_swin_hierarchical": model.pretrained_swin_hierarchical,
        "use_global_encoder_token": model.use_global_encoder_token,
        "global_encoder_checkpoint": model.global_encoder_checkpoint,
        "oracle_global_token": model.oracle_global_token,
        "global_encoder_checkpoint": model.global_encoder_checkpoint,
        "use_encoder_decoder": model.use_encoder_decoder,
        "encoder_decoder_use_grid_size": getattr(model, "encoder_decoder_use_grid_size", False),
        "use_excel": getattr(model, "use_excel", False),
        "excel_img_size": getattr(model, "excel_img_size", None),
        "excel_input_mean": getattr(model, "excel_input_mean", (0.5, 0.5, 0.5)),
        "excel_input_std": getattr(model, "excel_input_std", (0.5, 0.5, 0.5)),
        "use_full_excel": getattr(model, "use_full_excel", False),
        "excel_lvc_weight": getattr(model, "excel_lvc_weight", 1.0),
        "grid_size": model.grid_size,
        "transformer_d_model": model.transformer_d_model,
        "transformer_heads": model.transformer_heads,
        "transformer_layers": model.transformer_layers,
        # the frozen global encoder is left out: it's exactly global_encoder_checkpoint;
        # so is ExCEL's frozen CLIP (OpenAI's weights, reloaded from ~/.cache/clip)
        "state_dict": {k: v for k, v in model.state_dict().items() if not k.startswith(FROZEN_PREFIXES)},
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
        teacher_structural_weight=checkpoint.get("teacher_structural_weight", checkpoint.get("teacher_weight", 0.0)),
        teacher_structural_loss=checkpoint.get("teacher_structural_loss", checkpoint.get("teacher_loss", "correlation")),
        teacher_structural_loss_on_grid=checkpoint.get("teacher_structural_loss_on_grid", checkpoint.get("teacher_loss_on_grid", False)),
        teacher_coarse_weight=checkpoint.get("teacher_coarse_weight", checkpoint.get("teacher_cell_weight", 0.0)),
        teacher_mse_weight=checkpoint.get("teacher_mse_weight", 0.0),
        use_swin_transformer=checkpoint.get("use_swin_transformer", False),
        use_swin_hierarchical=checkpoint.get("use_swin_hierarchical", False),
        use_windowed_vit=checkpoint.get("use_windowed_vit", False),
        window_radius=checkpoint.get("window_radius", 2),
        pretrained_vit=checkpoint.get("pretrained_vit", False),
        pretrained_swin=checkpoint.get("pretrained_swin", False),
        pretrained_swin_hierarchical=checkpoint.get("pretrained_swin_hierarchical", False),
        use_global_encoder_token=checkpoint.get("use_global_encoder_token", False),
        oracle_global_token=checkpoint.get("oracle_global_token", False),
        global_encoder_checkpoint=checkpoint.get("global_encoder_checkpoint"),
        use_encoder_decoder=checkpoint.get("use_encoder_decoder", False),
        # False for checkpoints saved before this option existed (decoder's own 56x56 grid)
        encoder_decoder_use_grid_size=checkpoint.get("encoder_decoder_use_grid_size", False),
        # False for checkpoints saved before this option existed
        use_excel=checkpoint.get("use_excel", False),
        excel_img_size=checkpoint.get("excel_img_size"),
        excel_input_mean=checkpoint.get("excel_input_mean", (0.5, 0.5, 0.5)),
        excel_input_std=checkpoint.get("excel_input_std", (0.5, 0.5, 0.5)),
        use_full_excel=checkpoint.get("use_full_excel", False),
        excel_lvc_weight=checkpoint.get("excel_lvc_weight", 1.0),
        grid_size=checkpoint.get("grid_size", 8),
        transformer_d_model=checkpoint.get("transformer_d_model", 256),
        transformer_heads=checkpoint.get("transformer_heads", 8),
        transformer_layers=checkpoint.get("transformer_layers", 4),
        pretrained=False,  # weights come from the checkpoint's state_dict instead
        load_global_encoder=False,  # loaded on first use, from global_encoder_checkpoint
    )
    # older checkpoints still hold a copy of the frozen global encoder
    state_dict = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith(FROZEN_PREFIXES)}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.startswith(FROZEN_PREFIXES)]  # never saved
    if missing or unexpected:
        raise RuntimeError(f"checkpoint {path} doesn't match the model: missing {missing}, unexpected {unexpected}")
    model.to(device)
    image_processor = AutoImageProcessor.from_pretrained(path)
    return model, image_processor

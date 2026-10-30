"""A Swin Transformer drop-in replacement for heatmap_model.VisionTransformer.

Same constructor arguments, forward signature and outputs as
VisionTransformer, so HeatmapRegressor can use either one. The difference is
in the attention: instead of every token attending to every other token
(global, O(N^2) for N = grid_size^2 tokens), tokens attend only within
non-overlapping window_size x window_size windows, and every other layer
shifts the windows by window_size // 2 so information flows across window
borders (Liu et al., 2021, "Swin Transformer"):

    X  = patchify(image)                          # (batch, N, d), N = grid_size^2
    X' = [W-MSA block, SW-MSA block] * (num_layers / 2)
    logits = Linear(X')                           # (batch, N, 1)

Unlike the original Swin, there's no patch merging between stages: the token
grid stays grid_size x grid_size and d_model stays constant through every
layer, so each layer's output has the same (batch, N, d_model) shape as
VisionTransformer's (needed for use_vit_skip_connections). Positions come from
a learned relative position bias inside each window instead of an absolute
pos_embed. Trained from scratch (no pretrained weights), like
VisionTransformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Swin_T_Weights, swin_t


@torch.no_grad()
def _copy_tv_block(block, tv_block):
    """Copies a torchvision SwinTransformerBlock into a SwinBlock (they map 1:1)."""
    block.norm1.load_state_dict(tv_block.norm1.state_dict())
    block.norm2.load_state_dict(tv_block.norm2.state_dict())
    block.attn.qkv.load_state_dict(tv_block.attn.qkv.state_dict())
    block.attn.proj.load_state_dict(tv_block.attn.proj.state_dict())
    block.attn.relative_position_bias_table.copy_(tv_block.attn.relative_position_bias_table)
    block.mlp[0].load_state_dict(tv_block.mlp[0].state_dict())
    block.mlp[3].load_state_dict(tv_block.mlp[3].state_dict())


def _tv_patch_embed_weight(conv, in_channels):
    """torchvision Swin-T's patch embedding weight, (96, in_channels, 4, 4)."""
    weight = conv.weight  # (96, 3, 4, 4)
    if in_channels == 4:
        # segmentation channel: initialized to the mean of the RGB filters,
        # like cnn_based_models._expand_stem_conv
        weight = torch.cat([weight, weight.mean(dim=1, keepdim=True)], dim=1)
    return weight


def window_partition(x, window_size):
    """(batch, H, W, C) -> (batch * num_windows, window_size^2, C)."""
    batch, height, width, channels = x.shape
    x = x.view(batch, height // window_size, window_size, width // window_size, window_size, channels)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size * window_size, channels)


def window_reverse(windows, window_size, height, width):
    """(batch * num_windows, window_size^2, C) -> (batch, H, W, C), inverse of window_partition."""
    batch = windows.shape[0] // ((height // window_size) * (width // window_size))
    x = windows.view(batch, height // window_size, width // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(batch, height, width, -1)


class WindowAttention(nn.Module):
    """Multi-head self-attention within one window, plus a learned relative
    position bias (one value per head per relative (dy, dx) offset)."""

    def __init__(self, d_model, num_heads, window_size, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window_size - 1) ** 2, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # index into the bias table for every (query, key) pair in a window
        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size), torch.arange(window_size), indexing="ij",
        )).flatten(1)  # (2, n)
        relative = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window_size - 1)  # (n, n, 2)
        index = relative[..., 0] * (2 * window_size - 1) + relative[..., 1]  # (n, n)
        self.register_buffer("relative_position_index", index, persistent=False)

    def forward(self, x, mask=None, n_prefix=0):
        """x: (batch * num_windows, n, d_model). mask: optional additive
        float mask broadcastable to (batch * num_windows, n, n). n_prefix:
        number of leading non-window tokens in x (SwinBlock's CLS token
        copy), which get no relative position bias."""
        batch_windows, n, d_model = x.shape
        qkv = self.qkv(x).reshape(batch_windows, n, 3, self.num_heads, d_model // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (batch * num_windows, heads, n, head_dim)

        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        n_window = n - n_prefix
        attn_mask = bias.view(n_window, n_window, -1).permute(2, 0, 1).unsqueeze(0)  # (1, heads, n_window, n_window)
        attn_mask = F.pad(attn_mask, (n_prefix, 0, n_prefix, 0))  # (1, heads, n, n)
        if mask is not None:
            attn_mask = attn_mask + mask.unsqueeze(1)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch_windows, n, d_model)
        return self.proj(out)


class SwinBlock(nn.Module):
    """Pre-norm Swin block: (shifted) window attention + MLP, each residual.
    Operates on (batch, N, d_model) tokens laid out as a grid_size x grid_size
    grid, so it can stand in for an nn.TransformerEncoderLayer."""

    def __init__(self, d_model, num_heads, grid_size, window_size, shift, dropout=0.1,
                 isolate_masked_windows=False):
        super().__init__()
        # see forward's key_padding_mask handling
        self.isolate_masked_windows = isolate_masked_windows
        self.grid_size = grid_size
        self.window_size = window_size
        self.shift_size = window_size // 2 if shift else 0

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = WindowAttention(d_model, num_heads, window_size, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

        if self.shift_size:
            # after the cyclic shift, a window can hold tokens from regions
            # that aren't adjacent in the image -- mask attention between them
            region = torch.zeros(1, grid_size, grid_size, 1)
            slices = (slice(0, -window_size), slice(-window_size, -self.shift_size), slice(-self.shift_size, None))
            label = 0
            for h in slices:
                for w in slices:
                    region[:, h, w, :] = label
                    label += 1
            region_windows = window_partition(region, window_size).squeeze(-1)  # (num_windows, n)
            diff = region_windows[:, None, :] - region_windows[:, :, None]
            shift_mask = torch.zeros_like(diff).masked_fill(diff != 0, -100.0)  # (num_windows, n, n)
            self.register_buffer("shift_mask", shift_mask, persistent=False)
        else:
            self.shift_mask = None

    def forward(self, x, key_padding_mask=None, cls_token=None):
        """x: (batch, N, d_model). key_padding_mask: optional (batch, N) bool,
        True for tokens that no other token may attend to.

        cls_token: optional (batch, d_model) global token. A copy of it joins
        every window's attention (never masked, no relative position bias),
        so every token can attend to it; its own update is the mean of its
        copies' outputs over all windows, followed by the same MLP as the
        other tokens. Returns (x, cls_token) when given, else x."""
        batch, n_tokens, d_model = x.shape
        grid, window, shift = self.grid_size, self.window_size, self.shift_size

        shortcut = x
        x = self.norm1(x).view(batch, grid, grid, d_model)
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
        windows = window_partition(x, window)  # (batch * num_windows, n, d_model)
        num_windows = windows.shape[0] // batch
        n_prefix = 0
        if cls_token is not None:
            # window_partition is batch-major, so repeat_interleave lines the copies up
            cls_copies = self.norm1(cls_token).repeat_interleave(num_windows, dim=0).unsqueeze(1)
            windows = torch.cat([cls_copies, windows], dim=1)  # (batch * num_windows, 1 + n, d_model)
            n_prefix = 1

        mask = None
        if shift:
            mask = self.shift_mask.repeat(batch, 1, 1)  # (batch * num_windows, n, n)
        if key_padding_mask is not None:
            padding = key_padding_mask.view(batch, grid, grid, 1)
            if shift:
                padding = torch.roll(padding, shifts=(-shift, -shift), dims=(1, 2))
            padding = window_partition(padding, window).squeeze(-1)  # (batch * num_windows, n)
            # a window with no road token at all can't mask every key (an
            # all-masked row would make the attention softmax NaN). By default
            # it keeps every key: its outputs are off-road, so the loss never
            # sees them anyway. isolate_masked_windows=True instead lets each
            # of its tokens attend only to itself, so no off-road information
            # spreads -- needed by SwinTransformerHierarchical, where
            # PatchMerging later folds off-road tokens into road tokens
            all_masked = padding.all(dim=1)  # (batch * num_windows,)
            if self.isolate_masked_windows:
                n = padding.shape[1]
                padding = padding[:, None, :].repeat(1, n, 1)  # (batch * num_windows, n, n)
                padding[all_masked] = ~torch.eye(n, dtype=torch.bool, device=padding.device)
            else:
                padding = (padding & ~all_masked[:, None])[:, None, :]  # (batch * num_windows, 1, n)
            padding = torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, float("-inf"))
            mask = padding if mask is None else mask + padding
        if mask is not None and n_prefix:
            # the CLS key is never masked (and nor is its query row, when the mask has rows)
            mask = F.pad(mask, (n_prefix, 0, n_prefix if mask.shape[1] > 1 else 0, 0))

        windows = self.attn(windows, mask, n_prefix=n_prefix)
        if n_prefix:
            cls_update = windows[:, 0].view(batch, num_windows, d_model).mean(dim=1)  # (batch, d_model)
            windows = windows[:, n_prefix:]
        x = window_reverse(windows, window, grid, grid)
        if shift:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))

        x = shortcut + self.drop(x.reshape(batch, n_tokens, d_model))
        x = x + self.mlp(self.norm2(x))
        if cls_token is None:
            return x
        cls_token = cls_token + self.drop(cls_update)
        return x, cls_token + self.mlp(self.norm2(cls_token))


class SwinTransformer(nn.Module):
    """Interchangeable with heatmap_model.VisionTransformer (see the module
    docstring). grid_size must be a multiple of window_size.

    pretrained=True initializes it from stage 1 of torchvision's ImageNet
    Swin-T (swin_t, Swin_T_Weights.DEFAULT) -- the only part of a pretrained
    (hierarchical) Swin whose shape fits this constant-width, constant-grid
    model: the 4x4 patch embedding (+ its LayerNorm) and the 2 stage-1 blocks.
    That forces d_model=96 and num_heads=3, and requires a 4x4 patch
    (grid_size = image_size / 4, i.e. 56 at 224) and window_size=7. Layers
    beyond the first 2 (num_layers > 2) are trained from scratch at that
    width. load_pretrained_weights=False builds the pretrained architecture
    without downloading weights (e.g. when a checkpoint's state_dict will be
    loaded right after).

    Note: torchvision's Swin-T was trained with ImageNet mean/std
    normalization, not the [-1, 1] normalization of train.py's default ViT
    image processor; fine-tuning absorbs the difference, but passing a
    matching --model image processor is closer to how the weights were
    trained.

    cond_dim (e.g. 768 for HeatmapRegressor's global_token) adds a
    conditioning CLS token, like VisionTransformer's: forward's `cond`
    (batch, cond_dim) is projected to d_model and passed through every
    SwinBlock alongside the patch tokens (see SwinBlock.forward), then
    dropped before the head, so output shapes don't change. Pretrained Swin-T
    has no CLS token, so unlike VisionTransformer's it starts fresh, and it
    perturbs the pretrained stage-1 blocks from the first step."""

    def __init__(self, in_channels=3, image_size=224, grid_size=56, d_model=256,
                 num_heads=8, num_layers=4, dropout=0.1, window_size=7,
                 pretrained=False, load_pretrained_weights=True, cond_dim=None):
        super().__init__()
        assert image_size % grid_size == 0, "image_size must be divisible by grid_size"
        assert grid_size % window_size == 0, "grid_size must be divisible by window_size"
        patch_size = image_size // grid_size
        self.grid_size = grid_size

        if pretrained:
            assert patch_size == 4 and window_size == 7, \
                "pretrained Swin-T stage 1 needs a 4x4 patch (grid_size = image_size / 4) and window_size=7"
            d_model, num_heads = 96, 3
        # actual sizes (pretrained ones may differ from the arguments), e.g.
        # for HeatmapRegressor's ViTLayerFusion
        self.d_model = d_model
        self.num_layers = num_layers

        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.cond_dim = cond_dim
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, d_model)
        # Swin-T normalizes its patch embeddings; from scratch keeps none
        self.patch_norm = nn.LayerNorm(d_model) if pretrained else nn.Identity()
        # alternate regular (W-MSA) and shifted (SW-MSA) window blocks; no
        # shift needed when a single window already covers the whole grid
        self.layers = nn.ModuleList([
            SwinBlock(d_model, num_heads, grid_size, window_size,
                      shift=(i % 2 == 1 and window_size < grid_size), dropout=dropout)
            for i in range(num_layers)
        ])
        # pre-norm blocks leave the final output unnormalized; Swin-T has no
        # stage-1 final norm to copy, so this one starts fresh
        self.norm = nn.LayerNorm(d_model) if pretrained else nn.Identity()
        self.head = nn.Linear(d_model, 1)

        if pretrained and load_pretrained_weights:
            self._load_pretrained(in_channels)

    @torch.no_grad()
    def _load_pretrained(self, in_channels):
        """Copies torchvision Swin-T's patch embedding and stage-1 blocks
        into this module (blocks map 1:1 onto SwinBlock)."""
        features = swin_t(weights=Swin_T_Weights.DEFAULT).features
        conv, norm = features[0][0], features[0][2]

        self.patch_embed.weight.copy_(_tv_patch_embed_weight(conv, in_channels))
        self.patch_embed.bias.copy_(conv.bias)
        self.patch_norm.load_state_dict(norm.state_dict())

        for layer, tv_block in zip(self.layers, features[1]):
            _copy_tv_block(layer, tv_block)

    def forward(self, x, return_all_layers=False, key_padding_mask=None, cond=None):
        """Same contract as VisionTransformer.forward.

        x: (batch, in_channels, image_size, image_size).

        return_all_layers=False (default): returns logits, (batch, 1,
        grid_size, grid_size).

        return_all_layers=True: skips the final head and instead returns the
        list of every layer's own token output (each (batch, N, d_model)).

        key_padding_mask: optional (batch, N) bool, True for tokens that no
        other token may attend to (e.g. tokens outside the road mask).

        cond: optional (batch, cond_dim) conditioning vector, used as a CLS
        token (requires cond_dim; see the class docstring). It's never
        masked, and it's not part of any returned token output."""
        tokens = self.patch_embed(x)  # (batch, d_model, grid_size, grid_size)
        batch, d_model, gh, gw = tokens.shape
        tokens = self.patch_norm(tokens.flatten(2).transpose(1, 2))  # (batch, N, d_model)
        cls_token = self.cond_proj(cond) if cond is not None else None  # (batch, d_model)

        layer_outputs = []
        for layer in self.layers:
            if cls_token is None:
                tokens = layer(tokens, key_padding_mask=key_padding_mask)
            else:
                tokens, cls_token = layer(tokens, key_padding_mask=key_padding_mask, cls_token=cls_token)
            layer_outputs.append(tokens)
        if return_all_layers:
            return layer_outputs

        logits = self.head(self.norm(tokens))  # (batch, N, 1)
        return logits.transpose(1, 2).reshape(batch, 1, gh, gw)


class PatchMerging(nn.Module):
    """Halves the token grid and doubles the channels between Swin stages:
    concatenates each 2x2 neighborhood (4C), then LayerNorm + Linear to 2C."""

    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(4 * d_model)
        self.reduction = nn.Linear(4 * d_model, 2 * d_model, bias=False)

    def forward(self, x):
        """x: (batch, H, W, C) -> (batch, H/2, W/2, 2C)."""
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


class SwinTransformerHierarchical(nn.Module):
    """The original, hierarchical Swin Transformer (Swin-T sizes by default),
    as a multi-scale encoder: interchangeable with
    cnn_based_models.ConvNeXtMultiScaleEncoder, feeding UNetDecoder/FPNDecoder.

    A 4x4 patch embedding gives a 56x56 token grid (for 224x224 input); each of
    the 4 stages runs depths[i] SwinBlocks (alternating regular/shifted
    windows), and a PatchMerging between stages halves the grid and doubles
    the channels:

        stage:     1         2         3          4
        grid:      56x56     28x28     14x14      7x7
        channels:  96        192       384        768
        stride:    4         8         16         32

    pretrained=True initializes it from torchvision's ImageNet Swin-T
    (swin_t, Swin_T_Weights.DEFAULT), whose sizes are this class's defaults:
    the patch embedding (+ its LayerNorm), every block and every PatchMerging,
    and Swin-T's final norm as the stage-4 output norm. The stage 1-3 output
    norms have no pretrained counterpart and start fresh. Same normalization
    caveat as SwinTransformer (Swin-T was trained with ImageNet mean/std).
    load_pretrained_weights=False builds the pretrained architecture without
    downloading weights (e.g. when a checkpoint's state_dict will be loaded
    right after). Otherwise trained from scratch."""

    def __init__(self, in_channels=3, image_size=224, embed_dim=96, depths=(2, 2, 6, 2),
                 num_heads=(3, 6, 12, 24), window_size=7, dropout=0.1,
                 pretrained=False, load_pretrained_weights=True):
        super().__init__()
        if pretrained:
            assert (embed_dim, tuple(depths), tuple(num_heads), window_size) == (96, (2, 2, 6, 2), (3, 6, 12, 24), 7), \
                "pretrained Swin-T needs embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24), window_size=7"
        patch_size = 4
        grid = image_size // patch_size
        assert grid % (window_size * 2 ** (len(depths) - 1)) == 0, \
            "image_size // 4 must be divisible by window_size * 2^(num_stages - 1)"

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        # Swin-T normalizes its patch embeddings; from scratch keeps none
        self.patch_norm = nn.LayerNorm(embed_dim) if pretrained else nn.Identity()

        self.stages = nn.ModuleList()
        self.merges = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.out_channels = []
        d_model = embed_dim
        for i, (depth, heads) in enumerate(zip(depths, num_heads)):
            # no shift needed when a single window already covers the whole grid
            self.stages.append(nn.ModuleList([
                SwinBlock(d_model, heads, grid, window_size,
                          shift=(j % 2 == 1 and window_size < grid), dropout=dropout,
                          isolate_masked_windows=True)
                for j in range(depth)
            ]))
            self.norms.append(nn.LayerNorm(d_model))
            self.out_channels.append(d_model)
            if i < len(depths) - 1:
                self.merges.append(PatchMerging(d_model))
                d_model *= 2
                grid //= 2

        if pretrained and load_pretrained_weights:
            self._load_pretrained(in_channels)

    @torch.no_grad()
    def _load_pretrained(self, in_channels):
        """Copies torchvision Swin-T into this module: features alternates
        [patch embedding, stage 1, merge, stage 2, merge, stage 3, merge, stage 4]."""
        tv_swin = swin_t(weights=Swin_T_Weights.DEFAULT)
        features = tv_swin.features
        conv, norm = features[0][0], features[0][2]
        self.patch_embed.weight.copy_(_tv_patch_embed_weight(conv, in_channels))
        self.patch_embed.bias.copy_(conv.bias)
        self.patch_norm.load_state_dict(norm.state_dict())

        for blocks, tv_blocks in zip(self.stages, features[1::2]):
            for block, tv_block in zip(blocks, tv_blocks):
                _copy_tv_block(block, tv_block)
        for merge, tv_merge in zip(self.merges, features[2::2]):
            merge.load_state_dict(tv_merge.state_dict())
        self.norms[-1].load_state_dict(tv_swin.norm.state_dict())

    def forward(self, x, key_padding_mask=None):
        """x: (batch, in_channels, image_size, image_size).

        key_padding_mask: optional (batch, N) bool over the first stage's
        (image_size/4)^2 tokens, True for tokens that no other token may
        attend to (e.g. tokens outside the road mask). Downsampled for each
        later stage: a merged token is masked only if all 4 of its children
        were.

        Returns [C2, C3, C4, C5], each (batch, C, H, W), at strides
        [4, 8, 16, 32] -- same contract as ConvNeXtMultiScaleEncoder.forward."""
        tokens = self.patch_embed(x)  # (batch, embed_dim, grid, grid)
        batch, _, grid, _ = tokens.shape
        tokens = self.patch_norm(tokens.flatten(2).transpose(1, 2))  # (batch, N, embed_dim)

        features = []
        for i, (blocks, norm) in enumerate(zip(self.stages, self.norms)):
            for block in blocks:
                tokens = block(tokens, key_padding_mask=key_padding_mask)
            features.append(norm(tokens).transpose(1, 2).reshape(batch, -1, grid, grid))

            if i < len(self.merges):
                tokens = self.merges[i](tokens.view(batch, grid, grid, -1))  # (batch, grid/2, grid/2, 2C)
                grid //= 2
                tokens = tokens.reshape(batch, grid * grid, -1)
                if key_padding_mask is not None:
                    keep = (~key_padding_mask).float().view(batch, 1, grid * 2, grid * 2)
                    key_padding_mask = F.max_pool2d(keep, kernel_size=2).flatten(1) == 0
        return features

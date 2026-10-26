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

    def forward(self, x, mask=None):
        """x: (batch * num_windows, n, d_model). mask: optional additive
        float mask broadcastable to (batch * num_windows, n, n)."""
        batch_windows, n, d_model = x.shape
        qkv = self.qkv(x).reshape(batch_windows, n, 3, self.num_heads, d_model // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (batch * num_windows, heads, n, head_dim)

        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        attn_mask = bias.view(n, n, -1).permute(2, 0, 1).unsqueeze(0)  # (1, heads, n, n)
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

    def __init__(self, d_model, num_heads, grid_size, window_size, shift, dropout=0.1):
        super().__init__()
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

    def forward(self, x, key_padding_mask=None):
        """x: (batch, N, d_model). key_padding_mask: optional (batch, N) bool,
        True for tokens that no other token may attend to."""
        batch, n_tokens, d_model = x.shape
        grid, window, shift = self.grid_size, self.window_size, self.shift_size

        shortcut = x
        x = self.norm1(x).view(batch, grid, grid, d_model)
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
        windows = window_partition(x, window)  # (batch * num_windows, n, d_model)

        mask = None
        if shift:
            mask = self.shift_mask.repeat(batch, 1, 1)  # (batch * num_windows, n, n)
        if key_padding_mask is not None:
            padding = key_padding_mask.view(batch, grid, grid, 1)
            if shift:
                padding = torch.roll(padding, shifts=(-shift, -shift), dims=(1, 2))
            padding = window_partition(padding, window).squeeze(-1)  # (batch * num_windows, n)
            # a window with no road token at all keeps every key (an
            # all-masked row would make the attention softmax NaN); its
            # outputs are off-road, so the loss never sees them anyway
            padding = padding & ~padding.all(dim=1, keepdim=True)
            padding = torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, float("-inf"))[:, None, :]
            mask = padding if mask is None else mask + padding

        windows = self.attn(windows, mask)
        x = window_reverse(windows, window, grid, grid)
        if shift:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))

        x = shortcut + self.drop(x.reshape(batch, n_tokens, d_model))
        return x + self.mlp(self.norm2(x))


class SwinTransformer(nn.Module):
    """Interchangeable with heatmap_model.VisionTransformer (see the module
    docstring). grid_size must be a multiple of window_size."""

    def __init__(self, in_channels=3, image_size=224, grid_size=56, d_model=256,
                 num_heads=8, num_layers=4, dropout=0.1, window_size=7):
        super().__init__()
        assert image_size % grid_size == 0, "image_size must be divisible by grid_size"
        assert grid_size % window_size == 0, "grid_size must be divisible by window_size"
        patch_size = image_size // grid_size
        self.grid_size = grid_size

        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        # alternate regular (W-MSA) and shifted (SW-MSA) window blocks; no
        # shift needed when a single window already covers the whole grid
        self.layers = nn.ModuleList([
            SwinBlock(d_model, num_heads, grid_size, window_size,
                      shift=(i % 2 == 1 and window_size < grid_size), dropout=dropout)
            for i in range(num_layers)
        ])
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, return_all_layers=False, key_padding_mask=None):
        """Same contract as VisionTransformer.forward.

        x: (batch, in_channels, image_size, image_size).

        return_all_layers=False (default): returns logits, (batch, 1,
        grid_size, grid_size).

        return_all_layers=True: skips the final head and instead returns the
        list of every layer's own token output (each (batch, N, d_model)).

        key_padding_mask: optional (batch, N) bool, True for tokens that no
        other token may attend to (e.g. tokens outside the road mask)."""
        tokens = self.patch_embed(x)  # (batch, d_model, grid_size, grid_size)
        batch, d_model, gh, gw = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)  # (batch, N, d_model)

        layer_outputs = []
        for layer in self.layers:
            tokens = layer(tokens, key_padding_mask=key_padding_mask)
            layer_outputs.append(tokens)
        if return_all_layers:
            return layer_outputs

        logits = self.head(tokens)  # (batch, N, 1)
        return logits.transpose(1, 2).reshape(batch, 1, gh, gw)

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class VisionTransformer(nn.Module):
    """Alternative to the CNN-encoder + FPN/U-Net decoder: patchifies the
    image into a grid_size x grid_size token grid (X, a strided conv, ViT
    style), runs a transformer encoder over the tokens (X'), then projects
    each token to a single snow-intensity logit:

        X  = patchify(image) + pos_embed          # (batch, N, d), N = grid_size^2
        X' = TransformerEncoder(X)
        logits = Linear(X')                       # (batch, N, 1)

    reshaped to (batch, 1, grid_size, grid_size) -- a coarse logit-space
    heatmap, one value per patch. Trained from scratch by default.

    pretrained=True instead initializes it from a Hugging Face ViT checkpoint
    (pretrained_model_name, e.g. google/vit-base-patch16-224-in21k): its
    hidden size, heads, depth and layers (pre-norm + GELU) replace d_model,
    num_heads and num_layers, and its weights are copied into the same
    nn.TransformerEncoder -- so forward (key_padding_mask, return_all_layers)
    is unchanged. The CLS token is dropped. If grid_size isn't the
    checkpoint's native grid (14 for a /16 model at 224), the patch-embedding
    kernel and position embeddings are resized to fit -- workable, but the
    native grid is what the weights were trained for (and a finer grid with a
    ViT-Base gets expensive fast: 56x56 = 3136 tokens through 12 layers).
    num_layers truncates it to its first num_layers pretrained layers (capped
    at the checkpoint's depth); when truncated, the final LayerNorm starts
    fresh, since the pretrained one was fitted to the last layer's output.
    load_pretrained_weights=False builds the pretrained architecture without
    downloading weights (e.g. when a checkpoint's state_dict will be loaded
<<<<<<< HEAD
    right after).

    cond_dim (e.g. 768 for HeatmapRegressor's global_token) adds a
    conditioning CLS token: forward's `cond` (batch, cond_dim) is projected
    to d_model, given its own position embedding, and prepended to the patch
    tokens, so every patch token can attend to it in every layer; it's
    dropped again before the head, so output shapes don't change. With
    pretrained=True it takes the pretrained CLS token's slot: the projection
    starts at weight 0 / bias = the pretrained CLS embedding, and the
    position embedding at the CLS position's -- so training starts from
    exactly the pretrained ViT (with its CLS token) and learns from there
    how much to use `cond`."""

    def __init__(self, in_channels=3, image_size=224, grid_size=8, d_model=256,
                 num_heads=8, num_layers=None, dropout=0.1,
                 pretrained=False, pretrained_model_name="google/vit-base-patch16-224-in21k",
                 load_pretrained_weights=True, cond_dim=None):
=======
    right after)."""

    def __init__(self, in_channels=3, image_size=224, grid_size=8, d_model=256,
                 num_heads=8, num_layers=2, dropout=0.1,
                 pretrained=False, pretrained_model_name="google/vit-base-patch16-224-in21k",
                 load_pretrained_weights=True):
>>>>>>> main
        super().__init__()
        assert image_size % grid_size == 0, "image_size must be divisible by grid_size"
        patch_size = image_size // grid_size
        self.grid_size = grid_size

        if pretrained:
            config = AutoConfig.from_pretrained(pretrained_model_name)
            d_model, num_heads = config.hidden_size, config.num_attention_heads
            num_layers = min(num_layers, config.num_hidden_layers)  # keep only the first num_layers pretrained layers
            dim_feedforward, layer_norm_eps = config.intermediate_size, config.layer_norm_eps
        else:
            dim_feedforward, layer_norm_eps = d_model * 4, 1e-5
        # actual sizes (pretrained ones may differ from the arguments), e.g.
        # for HeatmapRegressor's ViTLayerFusion
        self.d_model = d_model
        self.num_layers = num_layers

        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, d_model))
<<<<<<< HEAD
        self.cond_dim = cond_dim
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, d_model)
            self.cond_pos = nn.Parameter(torch.zeros(1, 1, d_model))
=======
>>>>>>> main

        # pretrained ViTs are pre-norm with GELU; from scratch stays post-norm ReLU
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
            activation="gelu" if pretrained else "relu", norm_first=pretrained, layer_norm_eps=layer_norm_eps,
        )
        # enable_nested_tensor=False: otherwise the eval-mode fast path zeroes
        # out padded (masked) tokens' outputs while train mode doesn't
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        # pre-norm layers leave the final output unnormalized, so the
        # pretrained model's final LayerNorm goes before the head
        self.norm = nn.LayerNorm(d_model, eps=layer_norm_eps) if pretrained else nn.Identity()
        self.head = nn.Linear(d_model, 1)

        if pretrained and load_pretrained_weights:
            self._load_pretrained(pretrained_model_name, in_channels, patch_size)

    @torch.no_grad()
    def _load_pretrained(self, pretrained_model_name, in_channels, patch_size):
        """Copies a Hugging Face ViTModel's weights into this module."""
        hf = AutoModel.from_pretrained(pretrained_model_name, add_pooling_layer=False)

        weight = hf.embeddings.patch_embeddings.projection.weight  # (d_model, 3, p, p)
        if weight.shape[-1] != patch_size:
            # rescaled so a constant-color patch still gets the same embedding
            weight = F.interpolate(weight, size=(patch_size, patch_size), mode="bicubic", align_corners=False) \
                * (weight.shape[-1] / patch_size) ** 2
        if in_channels == 4:
            # segmentation channel: initialized to the mean of the RGB filters,
            # like cnn_based_models._expand_stem_conv
            weight = torch.cat([weight, weight.mean(dim=1, keepdim=True)], dim=1)
        self.patch_embed.weight.copy_(weight)
        self.patch_embed.bias.copy_(hf.embeddings.patch_embeddings.projection.bias)

        pos = hf.embeddings.position_embeddings[:, 1:]  # drop the CLS position
        native = int(pos.shape[1] ** 0.5)
        if native != self.grid_size:
            pos = F.interpolate(
                pos.reshape(1, native, native, -1).permute(0, 3, 1, 2),
                size=(self.grid_size, self.grid_size), mode="bicubic", align_corners=False,
            ).permute(0, 2, 3, 1).reshape(1, self.grid_size * self.grid_size, -1)
        self.pos_embed.copy_(pos)

<<<<<<< HEAD
        if self.cond_dim is not None:
            # conditioning token starts out as exactly the pretrained CLS token
            self.cond_proj.weight.zero_()
            self.cond_proj.bias.copy_(hf.embeddings.cls_token.view(-1))
            self.cond_pos.copy_(hf.embeddings.position_embeddings[:, :1])

=======
>>>>>>> main
        for layer, hf_layer in zip(self.transformer.layers, hf.encoder.layer):
            attention = hf_layer.attention.attention
            layer.self_attn.in_proj_weight.copy_(torch.cat([attention.query.weight, attention.key.weight, attention.value.weight]))
            layer.self_attn.in_proj_bias.copy_(torch.cat([attention.query.bias, attention.key.bias, attention.value.bias]))
            layer.self_attn.out_proj.load_state_dict(hf_layer.attention.output.dense.state_dict())
            layer.linear1.load_state_dict(hf_layer.intermediate.dense.state_dict())
            layer.linear2.load_state_dict(hf_layer.output.dense.state_dict())
            layer.norm1.load_state_dict(hf_layer.layernorm_before.state_dict())
            layer.norm2.load_state_dict(hf_layer.layernorm_after.state_dict())
        if self.num_layers == len(hf.encoder.layer):
            self.norm.load_state_dict(hf.layernorm.state_dict())

<<<<<<< HEAD
    def forward(self, x, return_all_layers=False, key_padding_mask=None, cond=None):
=======
    def forward(self, x, return_all_layers=False, key_padding_mask=None):
>>>>>>> main
        """x: (batch, in_channels, image_size, image_size).

        return_all_layers=False (default): returns logits, (batch, 1,
        grid_size, grid_size).

        return_all_layers=True: skips the final head and instead returns the
        list of every transformer layer's own token output (each (batch, N,
        d_model)), for use_vit_skip_connections -- manually looping
        self.transformer.layers rather than calling self.transformer(tokens)
        as a whole gives identical per-layer values (self.transformer has no
        final norm, so this changes nothing about the final-layer result).

        key_padding_mask: optional (batch, N) bool, True for tokens that no
<<<<<<< HEAD
        other token may attend to (e.g. tokens outside the road mask).

        cond: optional (batch, cond_dim) conditioning vector, prepended as a
        CLS token (requires cond_dim; see the class docstring). It's never
        masked, and it's stripped from every returned token output."""
=======
        other token may attend to (e.g. tokens outside the road mask)."""
>>>>>>> main
        tokens = self.patch_embed(x)  # (batch, d_model, grid_size, grid_size)
        batch, d_model, gh, gw = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)  # (batch, N, d_model)
        tokens = tokens + self.pos_embed

<<<<<<< HEAD
        n_prefix = 0
        if cond is not None:
            cls_token = self.cond_proj(cond).unsqueeze(1) + self.cond_pos  # (batch, 1, d_model)
            tokens = torch.cat([cls_token, tokens], dim=1)  # (batch, 1 + N, d_model)
            if key_padding_mask is not None:
                key_padding_mask = torch.cat([key_padding_mask.new_zeros(batch, 1), key_padding_mask], dim=1)
            n_prefix = 1

=======
>>>>>>> main
        if return_all_layers:
            layer_outputs = []
            for layer in self.transformer.layers:
                tokens = layer(tokens, src_key_padding_mask=key_padding_mask)
<<<<<<< HEAD
                layer_outputs.append(tokens[:, n_prefix:])
            return layer_outputs

        tokens = self.transformer(tokens, src_key_padding_mask=key_padding_mask)[:, n_prefix:]  # (batch, N, d_model)
=======
                layer_outputs.append(tokens)
            return layer_outputs

        tokens = self.transformer(tokens, src_key_padding_mask=key_padding_mask)  # (batch, N, d_model)
>>>>>>> main
        logits = self.head(self.norm(tokens))  # (batch, N, 1)
        return logits.transpose(1, 2).reshape(batch, 1, gh, gw)


class ViTLayerFusion(nn.Module):
    """Combines L spatial feature maps (one per transformer layer, e.g.
    H_1..H_4) via a learned, per-pixel softmax gate over which layer to trust:

        G = softmax(Conv_1x1([H_1, H_2, H_3, H_4]))   # (batch, L, H, W)
        H_fused = sum_i G_i * H_i
    """

    def __init__(self, num_layers, d_model):
        super().__init__()
        self.gate = nn.Conv2d(num_layers * d_model, num_layers, kernel_size=1)

    def forward(self, layer_features):
        """layer_features: list of L tensors, each (batch, d_model, H, W)."""
        stacked = torch.stack(layer_features, dim=1)  # (batch, L, d_model, H, W)
        concatenated = torch.cat(layer_features, dim=1)  # (batch, L*d_model, H, W)
        gate_weights = self.gate(concatenated).softmax(dim=1)  # (batch, L, H, W), sums to 1 over L
        return (gate_weights.unsqueeze(2) * stacked).sum(dim=1)  # (batch, d_model, H, W)

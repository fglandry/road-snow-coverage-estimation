"""Custom PyTorch model definitions for road snow coverage regression."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoImageProcessor, AutoModel

from models.patch_model import PatchRegressor
from time_embeddings import TimeEmbedding
from utils.patch_viz import visualize_patches_batch


class SnowCoverageEmbeddingRegressor(nn.Module):
    """Regression head on top of a Hugging Face vision backbone."""

    def __init__(self, backbone_name, use_segmentation_channel=False):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_segmentation_channel = use_segmentation_channel
        self.backbone = AutoModel.from_pretrained(backbone_name)

        if use_segmentation_channel:
            expand_patch_embedding_for_segmentation(self.backbone, self.backbone_name)

        # build regressor
        if hasattr(self.backbone.config, "hidden_size"):
            self.regressor = nn.Linear(self.backbone.config.hidden_size, 1)
        else:
            hidden_size = self.backbone.config.hidden_sizes[-1]
            self.regressor = nn.Linear(hidden_size, 1)

    def encode(self, pixel_values, segmentation=None):
        """Pooled global image embedding, (batch, hidden_size) -- the input to
        self.regressor. Also used by HeatmapRegressor's use_global_encoder_token."""
        if self.use_segmentation_channel:
            pixel_values = torch.cat([pixel_values, segmentation.unsqueeze(1)], dim=1)
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return pooled.flatten(1)

    def forward(self, pixel_values, history_pixel_values, timestamps, segmentation,
                labels=None,
                **kwargs):
        pooled = self.encode(pixel_values, segmentation)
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

    def __init__(self, backbone_name, history_len, num_heads=8, num_layers=2,
                 pretrained_backbone=None, # "/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260829_130505/best",
                 use_segmentation_channel=False,
                 pretrained_segmentation_backbone=None, # "/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260905_134326_segmented/best",
                 dropout=0.0,
                 use_patch_regressor=False, patch_regressor_backbone="facebook/convnext-tiny-224", patch_size=16, patch_regressor_weight=0.3, patch_coverage_threshold=0.99, max_patches_per_image=96, patch_regressor_batch_size=16,
                 patch_regressor_only=False,
                 pretrained_patch_regressor=None,  # e.g. /home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260910_184802_16px_patch/best
                 pretrained_model=None, # "/home/francois/MASTER/road-snow-coverage-estimation/checkpoints/DV_20260911_101253_seq_base/best",
                 patch_size_2=None, pretrained_patch_regressor_2=None,
                 add_segmentation_to_sequence=False,
                 add_segmentation_history_to_sequence=False,
                 segmentation_history_downsample_ratio=1,
                 skip_history_pixel_values=False):
        super().__init__()
        if patch_regressor_only and not use_patch_regressor:
            raise ValueError("patch_regressor_only=True requires use_patch_regressor=True")

        self.backbone_name = backbone_name
        self.history_len = history_len
        self.use_segmentation_channel = use_segmentation_channel
        self.backbone = AutoModel.from_pretrained(backbone_name)
        self.segmentation_backbone = AutoModel.from_pretrained(backbone_name)
        self.dropout = dropout
        # sequence-building options, used by forward unless overridden there;
        # persisted through save/load_checkpoint
        self.add_segmentation_to_sequence = add_segmentation_to_sequence
        self.add_segmentation_history_to_sequence = add_segmentation_history_to_sequence
        self.segmentation_history_downsample_ratio = segmentation_history_downsample_ratio
        self.skip_history_pixel_values = skip_history_pixel_values

        # applied (in forward) to whichever patches of the current frame lie
        # fully inside the segmentation mask; a completely separate small ViT,
        # not shared with self.backbone/self.segmentation_backbone
        self.use_patch_regressor = use_patch_regressor
        # when True, forward skips the whole temporal_encoder/history pipeline
        # entirely and predicts purely from patch_regressor's per-sample average
        # (self.backbone/self.temporal_encoder/self.regressor are still built,
        # just never exercised in forward -- they get no gradients this way)
        self.patch_regressor_only = patch_regressor_only
        self.patch_size = patch_size
        self.patch_regressor_weight = patch_regressor_weight
        self.patch_coverage_threshold = patch_coverage_threshold
        # caps how many of a sample's (best-coverage-first) patches actually go
        # through PatchRegressor; None means no cap. All patches are still found
        # by _extract_patches -- only inference is limited
        self.max_patches_per_image = max_patches_per_image
        # caps how many patches (across the whole flattened batch, not per
        # sample) go through a single self.patch_regressor call; larger totals
        # are split into sequential chunks (results are numerically identical
        # either way -- this only trades peak per-call memory for extra calls)
        self.patch_regressor_batch_size = patch_regressor_batch_size
        # second, independent patch regressor operating at its own patch size
        # (e.g. 16px vs 12px); None means disabled -- single-patch-regressor
        # behavior is unchanged. Persisted (unlike pretrained_patch_regressor_2,
        # whose weights end up baked into the state_dict anyway) since it
        # determines whether self.patch_regressor_2 and the wider
        # self.combine_attention exist at all
        self.patch_size_2 = patch_size_2
        if use_patch_regressor:
            self.patch_regressor = PatchRegressor(patch_regressor_backbone or backbone_name)
            self._patch_debug_index = 0  # incrementing filename counter for debug patch visualizations

            if pretrained_patch_regressor is not None and not self.patch_regressor_only:
                # e.g. a checkpoint previously trained with --use-patch-regressor
                # and --patch-regressor-only, now reused as a fixed feature
                # extractor inside a blended (non-patch-regressor-only) run
                self.patch_regressor.load_state_dict(load_patch_regressor_state_dict(pretrained_patch_regressor))
                print(f"Loaded pretrained patch regressor weights from {pretrained_patch_regressor}")
                for param in self.patch_regressor.parameters():
                    param.requires_grad = False

            if patch_size_2 is not None:
                self.patch_regressor_2 = PatchRegressor(patch_regressor_backbone or backbone_name)
                if pretrained_patch_regressor_2 is not None and not self.patch_regressor_only:
                    self.patch_regressor_2.load_state_dict(load_patch_regressor_state_dict(pretrained_patch_regressor_2))
                    print(f"Loaded pretrained patch regressor 2 weights from {pretrained_patch_regressor_2}")
                    for param in self.patch_regressor_2.parameters():
                        param.requires_grad = False
            

        if use_segmentation_channel:
            expand_patch_embedding_for_segmentation(self.backbone, self.backbone_name)

        if pretrained_backbone is not None:
            self.backbone.load_state_dict(load_backbone_state_dict(pretrained_backbone))
            print(f"Loaded pretrained backbone weights from {pretrained_backbone}")
            for param in self.backbone.parameters():
                param.requires_grad = False

        if pretrained_segmentation_backbone is not None:
            self.segmentation_backbone.load_state_dict(load_backbone_state_dict(pretrained_segmentation_backbone))
            print(f"Loaded pretrained segmentation backbone weights from {pretrained_segmentation_backbone}")
            for param in self.segmentation_backbone.parameters():
                param.requires_grad = False

        if hasattr(self.backbone.config, "hidden_size"):
            hidden_size = self.backbone.config.hidden_size
        else:
            hidden_size = self.backbone.config.hidden_sizes[-1]

        self.position_embedding = nn.Parameter(torch.zeros(history_len + 1, hidden_size))
        self.time_embedding = TimeEmbedding(hidden_size)
        self.segmentation_position_embedding = nn.Parameter(torch.zeros(hidden_size))
        # shares self.time_embedding (rather than a separate instance) so that
        # matching timestamps get an identical, directly comparable time code;
        # this modality vector is what lets the model tell the segmentation-history
        # sequence apart from the RGB one
        self.segmentation_history_modality_embedding = nn.Parameter(torch.zeros(hidden_size))

        # dropout=0 means no projection at all (not just a no-op Dropout), so
        # these submodules are only created when there's actually a use for them;
        # `dropout` is persisted through save/load_checkpoint so a reload always
        # reconstructs the same architecture (with or without proj) as training used
        self.use_proj = dropout > 0
        if self.use_proj:
            # applied after the RGB backbone's pooled output (_encode), independent
            # weights from segmentation_proj since the two backbones' features come
            # from different distributions
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.Dropout(dropout),
            )
            # same, but after the segmentation backbone's pooled output (_encode_segmentation)
            self.segmentation_proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.Dropout(dropout),
            )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            #dropout=dropout,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regressor = nn.Linear(hidden_size, 1)

        if use_patch_regressor:
            # one modality for the main model's preds, plus one per patch
            # regressor (1 or 2 depending on patch_size_2)
            num_modalities = 2 if patch_size_2 is None else 3
            self.combine_attention = nn.Sequential(
                nn.Linear(hidden_size + num_modalities, hidden_size // 2),
                nn.GELU(),
                nn.Linear(hidden_size // 2, num_modalities)
            )

        if pretrained_model is not None and not self.patch_regressor_only:
            # warm-starts the WHOLE model from a previously saved checkpoint
            compatible, skipped = load_compatible_state_dict(pretrained_model, self.state_dict())
            missing = [k for k in self.state_dict() if k not in compatible]
            self.load_state_dict(compatible, strict=False)
            print(f"Loaded pretrained model weights from {pretrained_model} ({len(compatible)} tensors)")
            if skipped:
                print(f"  skipped {len(skipped)} tensor(s) from the checkpoint with no shape-matching counterpart here")
            if missing:
                print(f"  {len(missing)} tensor(s) in this model had no match in the checkpoint (left at their initialized values)")

            # freeze exactly the parameters actually loaded from the checkpoint;
            # anything left at its fresh init (the `missing` tensors above) has
            # no pretrained values to rely on, so it stays trainable
            loaded_names = set(compatible)
            frozen = 0
            for name, param in self.named_parameters():
                if name in loaded_names:
                    param.requires_grad = False
                    frozen += 1
            print(f"  froze {frozen} loaded parameter tensor(s)")

    def forward(self, pixel_values, history_pixel_values, timestamps, segmentation, segmentation_history=None,
                labels=None,
                add_segmentation_to_sequence=None,
                add_segmentation_history_to_sequence=None,
                segmentation_history_downsample_ratio=None,
                skip_history_pixel_values=None,
                debug=False,
                combine_with_attention=True,
                combine_with_consensus=False):
        # None: use the value given to the constructor
        if add_segmentation_to_sequence is None:
            add_segmentation_to_sequence = self.add_segmentation_to_sequence
        if add_segmentation_history_to_sequence is None:
            add_segmentation_history_to_sequence = self.add_segmentation_history_to_sequence
        if segmentation_history_downsample_ratio is None:
            segmentation_history_downsample_ratio = self.segmentation_history_downsample_ratio
        if skip_history_pixel_values is None:
            skip_history_pixel_values = self.skip_history_pixel_values

        if self.patch_regressor_only:
            # skips self.backbone/self.segmentation_backbone/self.temporal_encoder/
            # self.regressor entirely -- predicts purely from patch_regressor
            preds, _ = self._patch_regressor_scores(pixel_values, segmentation, debug)
            loss = None
            if labels is not None:
                loss = F.mse_loss(preds, labels)
            return loss, preds

        # history_len is derived from timestamps (not history_pixel_values) so it
        # stays meaningful even when skip_history_pixel_values discards the RGB
        # history entirely -- segmentation_history still needs it below
        history_len = timestamps.shape[1] - 1

        # captured before use_segmentation_channel below turns pixel_values into
        # a 4-channel tensor -- patch_regressor always wants plain 3-channel RGB
        original_pixel_values = pixel_values

        if self.use_segmentation_channel:
            # each frame (current and historical) is concatenated with its own
            # segmentation mask, since the road-snow mask can vary over time
            pixel_values = torch.cat([pixel_values, segmentation.unsqueeze(1)], dim=1)  # (batch, 4, H, W)
            if not skip_history_pixel_values:
                history_pixel_values = torch.cat(
                    [history_pixel_values, segmentation_history.unsqueeze(2)], dim=2
                )  # (batch, history_len, 4, H, W)

        embeddings = []
        if not skip_history_pixel_values:
            for t in range(history_len):
                embeddings.append(self._encode(history_pixel_values[:, t]))
        current_idx = len(embeddings)
        embeddings.append(self._encode(pixel_values))

        sequence = torch.stack(embeddings, dim=1)  # (batch, current_idx + 1, hidden_size)

        # relative to the oldest frame, computed in double precision since raw
        relative_timestamps = (timestamps - timestamps[:, -1:]).float()
        time_emb = self.time_embedding(relative_timestamps.unsqueeze(-1))  # (batch, history_len + 1, hidden_size)

        # when history is skipped, only the current frame's (relative timestamp
        # 0) time embedding applies to `sequence`, which now holds just that token
        sequence = sequence + (time_emb[:, -1:] if skip_history_pixel_values else time_emb)

        if add_segmentation_to_sequence:
            # the segmentation mask isn't part of the temporal sequence, so it gets
            # its own (non-temporal) learned positional embedding instead of a time one
            segmentation_embedding = self._encode_segmentation(segmentation)
            segmentation_embedding = segmentation_embedding + self.segmentation_position_embedding
            sequence = torch.cat([sequence, segmentation_embedding.unsqueeze(1)], dim=1)

        if add_segmentation_history_to_sequence:
            # each historical mask becomes its own sequence element (unlike
            # add_segmentation_to_sequence's single current-frame token). Reuses
            # the same time_emb as the RGB sequence, so matching timestamps get
            # an identical, directly comparable time code, plus a learned
            # modality vector so the model can still tell this sequence apart
            # from the RGB one

            # only encode every segmentation_history_downsample_ratio-th historical
            # mask (anchored at the most recent one) -- RGB history_len is unaffected,
            # only the number of segmentation tokens added to the sequence shrinks
            keep_indices = downsample_indices(segmentation_history.shape[1], segmentation_history_downsample_ratio, segmentation_history.device)
            downsampled_segmentation_history = segmentation_history[:, keep_indices]
            downsampled_time_emb = time_emb[:, :history_len][:, keep_indices]

            segmentation_history_embeddings = self._encode_segmentation_history(downsampled_segmentation_history)
            segmentation_history_embeddings = (
                segmentation_history_embeddings + downsampled_time_emb + self.segmentation_history_modality_embedding
            )

            # also include the current frame's segmentation mask, with the same
            # time code as the current RGB frame (relative timestamp 0)
            current_segmentation_embedding = self._encode_segmentation(segmentation)
            current_segmentation_embedding = (
                current_segmentation_embedding + time_emb[:, -1:].squeeze(1) + self.segmentation_history_modality_embedding
            )
            segmentation_history_embeddings = torch.cat(
                [segmentation_history_embeddings, current_segmentation_embedding.unsqueeze(1)], dim=1
            )

            sequence = torch.cat([sequence, segmentation_history_embeddings], dim=1)

        encoded = self.temporal_encoder(sequence)

        current_embedding = encoded[:, current_idx]
        preds = self.regressor(current_embedding).squeeze(-1)

        if self.use_patch_regressor:
            #if self.patch_size_2 is not None and not combine_with_attention:
            #    raise ValueError(
            #        "combine_with_attention=False is not supported with a second patch regressor "
            #        "(patch_size_2 is set) -- the fixed-weight blend only combines two values"
            #    )

            patch_avg, has_patches = self._patch_regressor_scores(
                original_pixel_values, segmentation, debug, self.patch_regressor, self.patch_size
            )
            patch_avg = torch.where(has_patches, patch_avg, preds.detach())
            values = [preds, patch_avg]

            if self.patch_size_2 is not None:
                patch_avg_2, has_patches_2 = self._patch_regressor_scores(
                    original_pixel_values, segmentation, debug, self.patch_regressor_2, self.patch_size_2
                )
                patch_avg_2 = torch.where(has_patches_2, patch_avg_2, preds.detach())
                values.append(patch_avg_2)

            if combine_with_attention:
                # attention over the "modalities" (main model vs. each patch
                # regressor): a query built from the current frame's own
                # embedding plus the modalities' own scalar values produces one
                # softmax-normalized weight per modality, then the scalar
                # predictions are combined as a weighted sum
                values = torch.stack(values, dim=-1)  # (batch, num_modalities)
                fusion_input = torch.cat([current_embedding, values], dim=-1)
                attn_weights = self.combine_attention(fusion_input).softmax(dim=-1)
                preds = (attn_weights * values).sum(dim=-1)
                #consensus = (preds > 2) & (preds < 9)
                #preds = torch.where(consensus, new_preds, preds)
            elif combine_with_consensus:
                #increase_consensus = (patch_avg > preds) & (patch_avg_2 > preds) & (preds > 2)
                #decrease_consensus = (patch_avg < preds) & (patch_avg_2 < preds) & (preds > 2)
                #consensus = increase_consensus | decrease_consensus
                consensus = (preds > 2) & (preds < 9)
                average = 0.7*preds + 0.2*patch_avg + 0.1*patch_avg_2
                preds = torch.where(consensus, average, preds)
            else:
                if self.patch_size_2 is not None:
                    preds = (1 - self.patch_regressor_weight) * preds + self.patch_regressor_weight/2 * patch_avg + self.patch_regressor_weight/2 * patch_avg_2
                else:
                    preds = (1 - self.patch_regressor_weight) * preds + self.patch_regressor_weight * patch_avg

        loss = None
        if labels is not None:
            loss = F.mse_loss(preds, labels)
            #loss = F.huber_loss(preds, labels, delta=1.0)
        return loss, preds

    def _encode(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = pooled.flatten(1)
        return self.proj(pooled) if self.use_proj else pooled

    def _encode_segmentation(self, segmentation):
        """Encodes the (batch, H, W) binary road-snow mask with a separate
        backbone (same architecture as `self.backbone`, independent weights),
        replicated to 3 channels to match its expected input."""
        pixel_values = segmentation.unsqueeze(1).repeat(1, 3, 1, 1)
        outputs = self.segmentation_backbone(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = pooled.flatten(1)
        return self.segmentation_proj(pooled) if self.use_proj else pooled

    def _encode_segmentation_history(self, segmentation_history):
        """Encodes each frame of the (batch, history_len, H, W) historical
        road-snow masks with `self.segmentation_backbone` (same one used for
        `_encode_segmentation`), returning (batch, history_len, hidden_size)."""
        history_len = segmentation_history.shape[1]
        embeddings = [self._encode_segmentation(segmentation_history[:, t]) for t in range(history_len)]
        return torch.stack(embeddings, dim=1)

    def _extract_patches(self, pixel_values, segmentation, patch_size, coverage_threshold, max_patches=None):
        """Greedily finds non-overlapping `patch_size`x`patch_size` windows of
        `pixel_values` (batch, 3, H, W) that are (at least `coverage_threshold`)
        fully covered by `segmentation` (batch, H, W) -- i.e. patches that "fit
        into" the segmented area -- placed to maximize covered area rather than
        snapped to one fixed grid: at every step, the single highest-coverage
        window (at any pixel offset) that still meets the threshold is picked,
        then every window overlapping it is ruled out, repeating until nothing
        left clears the threshold (or, if `max_patches` is set, until that many
        patches have been picked for this sample -- since each step picks the
        best remaining coverage, this always keeps the `max_patches` best-fitting
        patches, not an arbitrary subset). This is a standard greedy (NMS-style)
        packing heuristic, not an exact/optimal cover.

        Returns (patches, sample_indices, positions):
          - patches: (N, 3, patch_size, patch_size), every kept patch across
            the whole batch -- None if no patch anywhere in the batch qualifies
          - sample_indices: (N,) which batch sample each patch came from -- also
            None in that case
          - positions: list (length batch) of that sample's list of (row, col)
            top-left corners, always returned (even empty) so debug
            visualization can show why nothing qualified"""
        batch, channels, height, width = pixel_values.shape
        max_row, max_col = height - patch_size + 1, width - patch_size + 1
        if max_row <= 0 or max_col <= 0:
            return None, None, [[] for _ in range(batch)]

        # coverage_map[b, r, c] = mean mask value of the patch_size window
        # whose top-left corner is (r, c) -- every possible pixel offset, not
        # just a fixed grid
        coverage_map = F.avg_pool2d(segmentation.unsqueeze(1), kernel_size=patch_size, stride=1).squeeze(1)

        all_patches = []
        sample_indices = []
        positions = []
        for b in range(batch):
            cov = coverage_map[b].clone()
            sample_positions = []
            while max_patches is None or len(sample_positions) < max_patches:
                best = cov.max()
                if best < coverage_threshold:
                    break
                row, col = divmod(int(cov.argmax()), cov.shape[1])
                sample_positions.append((row, col))
                all_patches.append(pixel_values[b, :, row:row + patch_size, col:col + patch_size])
                sample_indices.append(b)
                # suppress every window that would overlap the one just picked
                r0, r1 = max(0, row - patch_size + 1), min(max_row, row + patch_size)
                c0, c1 = max(0, col - patch_size + 1), min(max_col, col + patch_size)
                cov[r0:r1, c0:c1] = -1
            positions.append(sample_positions)

        if not all_patches:
            return None, None, positions
        patches = torch.stack(all_patches, dim=0)
        sample_indices = torch.tensor(sample_indices, device=pixel_values.device)
        return patches, sample_indices, positions

    def _patch_regressor_scores(self, pixel_values, segmentation, debug, patch_regressor=None, patch_size=None):
        """Runs `patch_regressor` (defaults to self.patch_regressor) over every
        patch of `pixel_values` (batch, 3, H, W) that fits into `segmentation`
        (batch, H, W) at `patch_size` (defaults to self.patch_size), per
        _extract_patches. Explicit args let this be called a second time for a
        second patch regressor at a different patch size. Returns:
          - avg_scores: (batch,) each sample's average patch score (0 for
            samples with no qualifying patch -- see `has_patches` for those)
          - has_patches: (batch,) bool, whether that sample had >=1 patch
        Also handles the optional --debug patch visualization and chunked/
        checkpointed PatchRegressor calls (self.patch_regressor_batch_size)."""
        patch_regressor = self.patch_regressor if patch_regressor is None else patch_regressor
        patch_size = self.patch_size if patch_size is None else patch_size

        patches, sample_indices, positions = self._extract_patches(
            pixel_values, segmentation, patch_size, self.patch_coverage_threshold,
            max_patches=self.max_patches_per_image,
        )

        if debug:
            self._patch_debug_index = visualize_patches_batch(
                pixel_values, segmentation, patch_size, positions,
                f"debug_samples/patches_{patch_size}px", self._patch_debug_index,
            )

        batch_size = pixel_values.shape[0]
        avg_scores = pixel_values.new_zeros(batch_size)
        has_patches = torch.zeros(batch_size, dtype=torch.bool, device=pixel_values.device)
        if patches is None:
            return avg_scores, has_patches

        if patches.shape[-1] != patch_regressor.image_size:
            patches = F.interpolate(
                patches, size=(patch_regressor.image_size, patch_regressor.image_size),
                mode="bilinear", align_corners=False,
            )
        if self.patch_regressor_batch_size is not None:
            # gradient checkpointing: don't keep every chunk's activations in
            # memory at once for backward -- recompute each chunk's activations
            # from scratch during backward instead, so peak VRAM no longer
            # grows with the number of chunks (trades some extra compute in
            # exchange). A no-op extra cost when grad isn't required (e.g. eval
            # under torch.no_grad()).
            patch_scores = torch.cat([
                checkpoint(patch_regressor, chunk, use_reentrant=False)
                for chunk in patches.split(self.patch_regressor_batch_size)
            ])  # (N,)
        else:
            patch_scores = patch_regressor(patches)  # (N,)

        patch_sum = avg_scores.new_zeros(batch_size).index_add(0, sample_indices, patch_scores)
        patch_count = avg_scores.new_zeros(batch_size).index_add(0, sample_indices, torch.ones_like(patch_scores))
        has_patches = patch_count > 0
        avg_scores = torch.where(has_patches, patch_sum / patch_count.clamp(min=1), avg_scores)
        return avg_scores, has_patches


def expand_patch_embedding_for_segmentation(backbone, backbone_name):
    """Expands `backbone`'s patch-embedding Conv2d from 3 (RGB) to 4 (RGB +
    segmentation) input channels in place, so the segmentation mask can be
    passed in as a 4th pixel_values channel. The new channel's weights start
    as the mean of the RGB channel weights, so the layer initially produces
    roughly the same output as the pretrained 3-channel one."""
    for name, module in backbone.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            parent_name, _, attr_name = name.rpartition(".")
            parent = backbone.get_submodule(parent_name) if parent_name else backbone

            new_conv = nn.Conv2d(
                in_channels=4,
                out_channels=module.out_channels,
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                bias=module.bias is not None,
            )
            with torch.no_grad():
                new_conv.weight[:, :3] = module.weight
                new_conv.weight[:, 3:] = module.weight.mean(dim=1, keepdim=True)
                if module.bias is not None:
                    new_conv.bias.copy_(module.bias)
            setattr(parent, attr_name, new_conv)

            # some backbones (ViT, DeiT, Swin, ...) validate the channel
            # count against a `num_channels` attribute/config separately
            # from the conv layer itself
            if hasattr(parent, "num_channels"):
                parent.num_channels = 4
            if hasattr(backbone.config, "num_channels"):
                backbone.config.num_channels = 4
            return
    raise ValueError(f"Could not find a 3-channel input Conv2d layer in {backbone_name} to expand for the segmentation channel")


def _load_submodule_state_dict(path, prefix):
    """Extract just the `<prefix>*` weights from a checkpoint saved by
    save_checkpoint, with the prefix stripped so the result can be loaded
    directly into that submodule."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    return {k[len(prefix):]: v for k, v in checkpoint["state_dict"].items() if k.startswith(prefix)}


def load_backbone_state_dict(path):
    """Extract just the `backbone.*` weights from a checkpoint saved by
    save_checkpoint. Works regardless of which model class saved it (e.g.
    SnowCoverageBasicRegressor or SnowCoverageRegressor), since both name
    their backbone attribute `backbone`."""
    return _load_submodule_state_dict(path, "backbone.")


def load_patch_regressor_state_dict(path):
    """Extract just the `patch_regressor.*` weights from a checkpoint saved by
    save_checkpoint (e.g. one trained with --use-patch-regressor and
    --patch-regressor-only)."""
    return _load_submodule_state_dict(path, "patch_regressor.")


def load_compatible_state_dict(path, model_state_dict):
    """Loads a full checkpoint's state_dict (saved by save_checkpoint) and
    filters it down to keys that exist in `model_state_dict` with matching
    shapes -- so this can warm-start a differently-configured model (e.g.
    different history_len, or with/without optional submodules like
    patch_regressor) rather than requiring an exact architecture match.
    Returns (compatible, skipped): `compatible` is ready to pass to
    load_state_dict(strict=False); `skipped` lists the checkpoint keys that
    didn't have a shape-matching counterpart."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    checkpoint_state_dict = checkpoint["state_dict"]
    compatible = {
        k: v for k, v in checkpoint_state_dict.items()
        if k in model_state_dict and v.shape == model_state_dict[k].shape
    }
    skipped = sorted(set(checkpoint_state_dict) - set(compatible))
    return compatible, skipped


def save_checkpoint(model, image_processor, path):
    """Save model weights (state_dict) and the image processor to `path`."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "backbone_name": model.backbone_name,
        "history_len": model.history_len if hasattr(model, "history_len") else 0,
        "use_segmentation_channel": getattr(model, "use_segmentation_channel", False),
        "dropout": getattr(model, "dropout", 0.0),
        "use_patch_regressor": getattr(model, "use_patch_regressor", False),
        "patch_regressor_backbone": model.patch_regressor.backbone_name if getattr(model, "use_patch_regressor", False) else None,
        "patch_size": getattr(model, "patch_size", 112),
        "patch_regressor_weight": getattr(model, "patch_regressor_weight", 0.3),
        "patch_coverage_threshold": getattr(model, "patch_coverage_threshold", 0.99),
        "max_patches_per_image": getattr(model, "max_patches_per_image", None),
        "patch_regressor_only": getattr(model, "patch_regressor_only", False),
        "patch_size_2": getattr(model, "patch_size_2", None),
        "add_segmentation_to_sequence": getattr(model, "add_segmentation_to_sequence", False),
        "add_segmentation_history_to_sequence": getattr(model, "add_segmentation_history_to_sequence", False),
        "segmentation_history_downsample_ratio": getattr(model, "segmentation_history_downsample_ratio", 1),
        "skip_history_pixel_values": getattr(model, "skip_history_pixel_values", False),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path / "model.pt")
    image_processor.save_pretrained(path)


def load_checkpoint(args, path, device):
    """Load a model + image processor previously saved with save_checkpoint."""
    path = Path(path)
    checkpoint = torch.load(path / "model.pt", map_location=device, weights_only=True)
    if args.encoder_only:
        model = SnowCoverageEmbeddingRegressor(checkpoint["backbone_name"], checkpoint.get("use_segmentation_channel", False))
        if any(not k.startswith(("backbone.", "regressor.")) for k in checkpoint["state_dict"]):
            # saved by another model class (e.g. SnowCoverageRegressor): only
            # its backbone fits this model, so self.regressor stays untrained
            model.backbone.load_state_dict(load_backbone_state_dict(path))
            print(f"Loaded only the backbone weights from {path} (checkpoint is not an encoder-only model); the regressor head is untrained")
            model.to(device)
            return model, AutoImageProcessor.from_pretrained(path)
    else:
        model = SnowCoverageRegressor(
            checkpoint["backbone_name"], checkpoint["history_len"],
            use_segmentation_channel=checkpoint.get("use_segmentation_channel", False),
            dropout=checkpoint.get("dropout", 0.0),
            use_patch_regressor=checkpoint.get("use_patch_regressor", False),
            patch_regressor_backbone=checkpoint.get("patch_regressor_backbone", None),
            patch_size=checkpoint.get("patch_size", 112),
            patch_regressor_weight=checkpoint.get("patch_regressor_weight", 0.3),
            patch_coverage_threshold=checkpoint.get("patch_coverage_threshold", 0.99),
            max_patches_per_image=checkpoint.get("max_patches_per_image", None),
            patch_regressor_only=checkpoint.get("patch_regressor_only", False),
            patch_size_2=checkpoint.get("patch_size_2", None),
            add_segmentation_to_sequence=checkpoint.get("add_segmentation_to_sequence", False),
            add_segmentation_history_to_sequence=checkpoint.get("add_segmentation_history_to_sequence", False),
            segmentation_history_downsample_ratio=checkpoint.get("segmentation_history_downsample_ratio", 1),
            skip_history_pixel_values=checkpoint.get("skip_history_pixel_values", False),
            # weights come from the checkpoint's state_dict instead
            pretrained_backbone=None, pretrained_segmentation_backbone=None, pretrained_model=None,
        )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    image_processor = AutoImageProcessor.from_pretrained(path)
    return model, image_processor


def downsample_indices(length, ratio, device=None):
    """Indices (increasing, i.e. chronological) keeping every `ratio`-th
    element of a length-`length` sequence, anchored at the most recent
    element (the last index) and stepping backward -- e.g. length=15, ratio=4
    -> [2, 6, 10, 14]. `ratio` <= 1 keeps every index."""
    if ratio <= 1:
        return torch.arange(length, device=device)
    return torch.arange(length - 1, -1, -ratio, device=device).flip(0)

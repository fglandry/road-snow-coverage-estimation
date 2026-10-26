"""Visualizes SnowCoverageRegressor's temporal_encoder self-attention -- how
much the current-frame token attends to every other sequence element -- for
debugging/inspection. Meant to run over a trained checkpoint (--test-only-path)
with --debug set, not during normal training.

nn.TransformerEncoderLayer calls its self-attention with need_weights=False
internally (for performance), so the weights aren't normally accessible; the
capture_temporal_attention context manager temporarily patches each layer's
self_attn to force need_weights=True for the duration of one forward pass.
"""

from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from dataset import collate_batch
from models.model import downsample_indices


@contextmanager
def capture_temporal_attention(model):
    """Temporarily patches every layer of `model.temporal_encoder` to return
    its self-attention weights (per-head, not averaged). Yields a list that
    self-attention weight tensors -- one (batch, num_heads, seq_len, seq_len)
    per layer, in layer order -- are appended to as the forward pass runs.

    TransformerEncoderLayer can bypass this Python self_attn.forward() call
    entirely in favor of a fused native kernel ("fastpath") when (among other
    conditions) the module is in eval mode, which would silently make the
    patch below a no-op. Rather than relying on a torch-version-specific
    toggle (e.g. torch.backends.mha, only available on newer torch), this
    forces temporal_encoder into train() mode for the duration, since "the
    module is training" has reliably disabled the fastpath across torch
    versions -- note this does mean any Dropout inside temporal_encoder is
    active (non-deterministic) while this context is open."""
    captured = []
    patched = []
    was_training = model.temporal_encoder.training
    model.temporal_encoder.train(True)

    for layer in model.temporal_encoder.layers:
        attn = layer.self_attn
        original_forward = attn.forward

        def patched_forward(query, key, value, *args, _original=original_forward, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False
            output, weights = _original(query, key, value, *args, **kwargs)
            captured.append(weights.detach())
            return output, weights

        attn.forward = patched_forward
        patched.append((attn, original_forward))

    try:
        yield captured
    finally:
        for attn, original_forward in patched:
            attn.forward = original_forward
        model.temporal_encoder.train(was_training)


def sequence_labels(history_len, add_segmentation_to_sequence=False,
                     add_segmentation_history_to_sequence=False, segmentation_history_downsample_ratio=1,
                     skip_history_pixel_values=False):
    """Human-readable label for each position of the sequence built by
    SnowCoverageRegressor.forward, in the same order tokens are concatenated
    there: RGB history, RGB current, [current seg], [history seg, current seg].
    `skip_history_pixel_values` drops the RGB history labels, matching the
    model's own skip_history_pixel_values behavior."""
    labels = [] if skip_history_pixel_values else [f"rgb t-{history_len - i}" for i in range(history_len)]
    labels.append("rgb current")

    if add_segmentation_to_sequence:
        labels.append("seg current (single token)")

    if add_segmentation_history_to_sequence:
        kept_indices = downsample_indices(history_len, segmentation_history_downsample_ratio).tolist()
        labels += [f"seg t-{history_len - idx}" for idx in kept_indices]
        labels.append("seg current")

    return labels


def plot_attention_map(attn_weights, labels, current_idx, out_path, title=None):
    """For each temporal_encoder layer, bar-charts how much the current-frame
    token (query position `current_idx`) attends to every sequence element,
    averaged across attention heads. `attn_weights` is a single sample's list
    of (1, num_heads, seq_len, seq_len) tensors, as produced by
    capture_temporal_attention."""
    num_layers = len(attn_weights)
    fig, axes = plt.subplots(num_layers, 1, figsize=(max(6, 0.4 * len(labels)), 3 * num_layers), squeeze=False)

    for layer_idx, weights in enumerate(attn_weights):
        current_attn = weights[0, :, current_idx, :].mean(dim=0).cpu().numpy()
        ax = axes[layer_idx, 0]
        ax.bar(range(len(labels)), current_attn)
        ax.axvline(current_idx - 0.5, color="red", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_ylabel("attention weight")
        ax.set_title(f"layer {layer_idx}")

    if title:
        fig.suptitle(title)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def visualize_temporal_attention(model, test_set, device, out_dir,
                                  add_segmentation_to_sequence=False,
                                  add_segmentation_history_to_sequence=False,
                                  segmentation_history_downsample_ratio=1,
                                  skip_history_pixel_values=False):
    """Runs `model` over every sample of `test_set` one at a time, capturing
    self.temporal_encoder's per-layer self-attention and saving a bar-chart
    visualization (one PNG per sample) of how much the current frame's token
    attends to every other sequence element. No-op if `model` has no
    temporal_encoder (e.g. --encoder_only)."""
    if not hasattr(model, "temporal_encoder"):
        print("  attention viz: model has no temporal_encoder (--encoder_only), skipping")
        return

    out_dir = Path(out_dir) / "attention_maps"
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_batch)

    was_training = model.training
    model.eval()
    n = 0
    with torch.no_grad():
        for idx, (pixel_values, segmentation, segmentation_history, history_pixel_values, timestamps, labels) in enumerate(loader):
            pixel_values = pixel_values.to(device)
            segmentation = segmentation.to(device)
            if segmentation_history is not None:
                segmentation_history = segmentation_history.to(device)
            history_pixel_values = history_pixel_values.to(device)
            timestamps = timestamps.to(device)

            history_len = history_pixel_values.shape[1]
            current_idx = 0 if skip_history_pixel_values else history_len
            labels_for_axes = sequence_labels(
                history_len, add_segmentation_to_sequence, add_segmentation_history_to_sequence,
                segmentation_history_downsample_ratio, skip_history_pixel_values,
            )

            with capture_temporal_attention(model) as attn_weights:
                _, preds = model(
                    pixel_values=pixel_values,
                    history_pixel_values=history_pixel_values,
                    timestamps=timestamps,
                    segmentation=segmentation,
                    segmentation_history=segmentation_history,
                    add_segmentation_to_sequence=add_segmentation_to_sequence,
                    add_segmentation_history_to_sequence=add_segmentation_history_to_sequence,
                    segmentation_history_downsample_ratio=segmentation_history_downsample_ratio,
                    skip_history_pixel_values=skip_history_pixel_values,
                )

            if not attn_weights:
                raise RuntimeError(
                    "capture_temporal_attention captured no attention weights -- this torch version's "
                    "TransformerEncoderLayer likely bypassed self_attn.forward() via a fused fastpath kernel. "
                    "Try forcing model.train(True) (accepting dropout being active) before calling this, "
                    "or check for a torch.backends.mha-equivalent fastpath toggle for your torch version."
                )

            plot_attention_map(
                attn_weights, labels_for_axes, current_idx=current_idx,
                out_path=out_dir / f"sample_{idx:04d}.png",
                title=f"sample {idx}  label={labels.item():.2f}  pred={preds.item():.2f}",
            )
            n = idx + 1

    model.train(was_training)
    print(f"  attention viz: saved {n} attention maps to {out_dir}")

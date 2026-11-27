"""Text Semantic Enrichment (TSE) of ExCEL: an attribute bank (k-means
centers of CLIP-encoded LLM descriptions of each foreground class), and the
aggregation of each class's text embedding with its closest attributes.

Adapted from ExCEL's model/load_attr.py. Changes from the original:
  - the bank and the descriptions file are explicit paths (the original
    derived them from dataset_name, relative to the working directory);
  - the bank is built with the text encoder passed in (the ExCEL encoder: its
    text tower is CLIP's, untouched), not a second CLIP model;
  - no hard-coded .cuda(): everything follows `text_features`' device.
The clustering and the aggregation math are unchanged.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans

from . import clip


@torch.no_grad()
def attr_clustering(encoder, json_file, num_attr_clusters, out_file=None, device="cpu"):
    """Encodes every description in `json_file` ({class name: [description,
    ...]}) with `encoder`'s CLIP text tower and clusters them into
    `num_attr_clusters` attributes. Returns [cluster centers (embed_dim,
    num_attr_clusters), per-class activated-cluster flags (num_classes,
    num_attr_clusters)], saved to `out_file` when given."""
    with open(json_file) as f:
        descriptions = json.load(f)
    num_classes = len(descriptions)

    all_descriptions_embeddings = []
    for desc in descriptions.values():
        sentences = [item.lower() for item in desc]
        encoded_input = clip.tokenize(sentences).to(device)
        sentence_embeddings = encoder.encode_text(encoded_input).float()
        all_descriptions_embeddings.append(torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1).cpu())
    all_descriptions_embeddings_tensor = torch.cat(all_descriptions_embeddings, dim=0)

    n_clusters = num_attr_clusters
    if n_clusters > len(all_descriptions_embeddings_tensor):
        raise ValueError(f"num_attr_clusters={n_clusters} exceeds the {len(all_descriptions_embeddings_tensor)} "
                         f"descriptions in {json_file}")
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(all_descriptions_embeddings_tensor.numpy())

    desc_class_idx_list = torch.cat([torch.tensor([class_idx] * len(class_desc))
                                     for class_idx, class_desc in enumerate(all_descriptions_embeddings)])
    ground_truth_all_classes = []
    for class_idx in range(num_classes):
        activated_clusters = np.unique(kmeans.labels_[desc_class_idx_list.numpy() == class_idx])
        ground_truth = np.zeros(n_clusters)
        ground_truth[activated_clusters] = 1
        ground_truth_all_classes.append(ground_truth)
    ground_truth_all_classes = torch.tensor(np.array(ground_truth_all_classes)).float()

    cluster_embedding_bank = torch.tensor(kmeans.cluster_centers_.transpose(1, 0))
    cluster_bank = [cluster_embedding_bank, ground_truth_all_classes]
    if out_file is not None:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        torch.save(cluster_bank, out_file)
        print(f"ExCEL: saved a {n_clusters}-attribute bank to {out_file}")
    return cluster_bank


def load_attr_bank(attr_bank, encoder=None, json_file=None, num_attr_clusters=None, device="cpu"):
    """The attribute bank at `attr_bank`, built from `json_file` (and saved
    there) on first use."""
    if Path(attr_bank).is_file():
        return torch.load(attr_bank, map_location="cpu")
    if encoder is None or json_file is None or num_attr_clusters is None:
        raise FileNotFoundError(f"no attribute bank at {attr_bank}, and no descriptions to build it from")
    return attr_clustering(encoder, json_file, num_attr_clusters, out_file=attr_bank, device=device)


def attr_aggregate(text_features, attr_bank, num_classes, topK=0.9):
    """Enriches the first `num_classes` (foreground) rows of `text_features`
    (num_texts, embed_dim) with a softmax over their most similar attributes
    (all but the least similar (1 - topK) fraction); background rows pass
    through. Returns (normalized text embeddings (embed_dim, num_texts),
    attribute flags)."""
    attr_features, attr_flag = attr_bank
    attr_features = attr_features.to(text_features.device, text_features.dtype)
    attr_flag = attr_flag.to(text_features.device)
    fg_text = text_features[:num_classes]
    bg_text = text_features[num_classes:]

    corr = (fg_text @ attr_features).softmax(dim=-1)
    if topK is not None:
        topk = int((1 - topK) * attr_features.shape[1])
        attn_logit = fg_text @ attr_features
        corr, idx = torch.sort(attn_logit, dim=-1, descending=True)
        if topk > 0:  # (the original's corr[:, -0:] would mask every attribute)
            corr[:, -topk:] = float('-inf')
        restored_corr = torch.zeros_like(corr)
        restored_corr.scatter_(-1, idx, corr)
        corr = restored_corr.softmax(dim=-1)
    text_attri_agg = corr @ attr_features.t() + fg_text

    text_attri_agg = torch.cat([text_attri_agg, bg_text], dim=0)
    text_attri_agg = (text_attri_agg / text_attri_agg.norm(dim=1, keepdim=True)).permute(1, 0)
    return text_attri_agg, attr_flag

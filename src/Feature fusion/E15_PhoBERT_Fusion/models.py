"""Modular PhoBERT Fusion Classifier supporting E15-A, E15-B, E15-C, E15-D."""

import torch
import torch.nn as nn
from transformers import AutoModel


class PhoBERTFusionClassifier(nn.Module):
    """PhoBERT [CLS] representation fused with optional metadata and TF-IDF SVD features."""

    def __init__(
        self,
        model_name: str,
        num_classes: int = 4,
        meta_dim: int = 0,
        tfidf_dim: int = 0,
        dropout: float = 0.2,
        local_files_only: bool = False,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        hidden_size = self.encoder.config.hidden_size
        self.meta_dim = meta_dim
        self.tfidf_dim = tfidf_dim

        total_dim = hidden_size + meta_dim + tfidf_dim
        self.norm = nn.LayerNorm(total_dim)
        self.dropout = nn.Dropout(dropout)
        if meta_dim > 0 or tfidf_dim > 0:
            self.fusion = nn.Sequential(
                nn.Linear(total_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )
        else:
            self.fusion = nn.Linear(total_dim, num_classes)

    def forward(self, input_ids, attention_mask, meta_feats=None, tfidf_feats=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = outputs.last_hidden_state[:, 0, :]
        parts = [cls_repr]
        if self.meta_dim > 0 and meta_feats is not None:
            parts.append(meta_feats)
        if self.tfidf_dim > 0 and tfidf_feats is not None:
            parts.append(tfidf_feats)
        fused = torch.cat(parts, dim=1)
        fused = self.dropout(self.norm(fused))
        return self.fusion(fused)

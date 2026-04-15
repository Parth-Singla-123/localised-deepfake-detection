import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from .models.vit import VitEncoder
from .losses import FocalLoss
from sklearn.metrics import f1_score
import pytorch_lightning as pl

from .geometry_encoder import GeometryEncoder3D

class Model(pl.LightningModule):
    def __init__(
        self,
        norm_layer=nn.LayerNorm,
        embed_dim=768,
        use_mean_pooling=True,
        fc_drop_rate=0.0,
        num_heads=12,
    ):
        super().__init__()
        # Video encoder (VFE) remains the same
        self.video_encoder = VitEncoder(qkv_bias=True)

        # NEW: 3D geometry encoder (ST-GCN-based)
        self.geometry_encoder = GeometryEncoder3D(
            num_nodes=468,
            in_channels=3,
            hidden_channels=64,
            embed_dim=embed_dim,
        )

        # NEW: cross-attention to fuse video tokens with geometry token
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.norm = nn.Identity() if use_mean_pooling else norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None
        self.fc_dropout = nn.Dropout(p=fc_drop_rate) if fc_drop_rate > 0 else nn.Identity()
        self.clf_head = nn.Linear(embed_dim, 2)
        self.focal_loss = FocalLoss(alpha=1, gamma=2)

    def forward_features(self, videos, geometry):
        """
        videos:   (B, 3, T, H, W)
        geometry: (B, T, 468, 3)
        """
        # --- Video tokens ---
        # Analogous to VitEncoder.encode_input (patch + pos)
        x_v = self.video_encoder.encode_input(videos)  # (B, N_patches, D)

        # --- Geometry embedding ---
        g = self.geometry_encoder(geometry)  # (B, D)
        g = g.unsqueeze(1)  # (B, 1, D) -> single geometry token

        # --- Cross-attention fusion ---
        # Query: video tokens; Key/Value: geometry token
        # "RGB pixels ask the 3D landmarks where/what is moving"
        fused, _ = self.cross_attn(
            query=x_v,   # (B, N_patches, D)
            key=g,       # (B, 1, D)
            value=g,     # (B, 1, D)
        )

        # Optionally, you can add a residual with original x_v:
        x = x_v + fused

        # Pass through final norm from ViT backbone
        x = self.video_encoder.backbone.norm(x)  # (B, N_patches, D)
        return x

    def forward(self, videos, geometry):
        # videos:   B x 3 x T x 224 x 224
        # geometry: B x T x 468 x 3
        encodings = self.forward_features(videos, geometry)
        x = self.norm(encodings)
        x = self.fc_norm(x.mean(1))
        logits = self.clf_head(self.fc_dropout(x))
        return logits

    def calculate_clf_loss(self, logits, gt):
        gt = gt.long()
        return self.focal_loss(logits, gt)

    def training_step(self, batch, batch_idx):
        videos, geometry, labels = batch['video'], batch['geometry'], batch['labels']
        logits = self(videos, geometry)
        loss = self.calculate_clf_loss(logits, labels)
        self.log("train/clf_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        videos, geometry, labels = batch['video'], batch['geometry'], batch['labels']
        with torch.no_grad():
            logits = self(videos, geometry)
        loss = self.calculate_clf_loss(logits, labels)
        self.log("val/clf_loss", loss, prog_bar=True)

        preds = torch.argmax(logits, dim=1)
        acc = torch.sum(preds == labels) / len(labels)
        f1 = f1_score(labels.cpu(), preds.cpu())
        self.log("val/acc", acc, prog_bar=True)
        self.log("val/f1", f1, prog_bar=True)
        self.log("val/TP", torch.sum((preds == 1) & (labels == 1)).float())
        self.log("val/TN", torch.sum((preds == 0) & (labels == 0)).float())
        self.log("val/FP", torch.sum((preds == 1) & (labels == 0)).float())
        self.log("val/FN", torch.sum((preds == 0) & (labels == 1)).float())
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-5)
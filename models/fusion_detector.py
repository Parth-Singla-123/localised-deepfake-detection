import torch
import torch.nn as nn
from typing import Optional

from .geometry_gcn import GeometryAwareGCN


class FusedDeepfakeDetector(nn.Module):
    """
    Visual branch: (B, 1280) -> 128
    Geometry branch: (B, T, 468, 3) -> 128
    Fusion: concat -> 256 -> classifier 2
    Optional: cross-attention (simple token attention) before classification.
    """
    def __init__(
        self,
        visual_in: int = 1280,
        hidden: int = 128,
        num_classes: int = 2,
        use_cross_attention: bool = True,
        num_heads: int = 4,
    ):
        super().__init__()
        self.visual_mlp = nn.Sequential(
            nn.Linear(visual_in, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(512, hidden),
            nn.ReLU(inplace=True),
        )

        self.geometry = GeometryAwareGCN(out_dim=hidden)

        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=num_heads, batch_first=True)

        self.fuse_mlp = nn.Sequential(
            nn.Linear(hidden * 2, hidden * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden * 2, hidden * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.classifier = nn.Linear(hidden * 2, num_classes)

    def forward(
        self,
        visual_features: torch.Tensor,
        landmark_features: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        visual_features:   (B, T, 1280) or (B, 1280)
        landmark_features: (B, T, 468, 3)
        returns logits: (B, 2)
        """
        if visual_features.dim() == 3:
            if lengths is None:
                v = visual_features.mean(dim=1)  # pool over frames -> (B, 1280)
            else:
                T = visual_features.size(1)
                lengths = lengths.to(visual_features.device).clamp(min=1, max=T)
                mask = (
                    torch.arange(T, device=visual_features.device)[None, :] < lengths[:, None]
                ).unsqueeze(-1).float()
                summed = (visual_features * mask).sum(dim=1)
                v = summed / lengths.unsqueeze(1).float()
        else:
            v = visual_features
        v = self.visual_mlp(v)  # (B, 128)

        g = self.geometry(landmark_features)  # (B, 128)

        if self.use_cross_attention:
            # treat v as query token, g as key/value token
            q = v.unsqueeze(1)  # (B,1,128)
            kv = g.unsqueeze(1)  # (B,1,128)
            attn_out, _ = self.cross_attn(query=q, key=kv, value=kv)
            v = v + attn_out.squeeze(1)

        fused = torch.cat([v, g], dim=1)  # (B, 256)
        fused = self.fuse_mlp(fused)
        logits = self.classifier(fused)
        return logits




import torch
import torch.nn as nn
import torch.nn.functional as F


def build_face_mesh_adjacency(num_nodes: int = 468) -> torch.Tensor:
    """
    Lightweight static adjacency for the face mesh.
    For a fully accurate mesh, you can populate edges from MediaPipe's face mesh topology.

    Returns:
      A: (V, V) float tensor with self-loops.
    """
    A = torch.eye(num_nodes, dtype=torch.float32)
    # Minimal connectivity (placeholder): connect each node to its neighbors i-1 and i+1
    # This keeps the code dependency-free and stable for a college project.
    idx = torch.arange(num_nodes - 1)
    A[idx, idx + 1] = 1.0
    A[idx + 1, idx] = 1.0
    return A


class GraphConv(nn.Module):
    """
    Simple adjacency-matrix graph convolution:
      X' = A_norm X W

    X: (B, V, C)
    A: (V, V)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        x: (B*T, V, C_in)
        A: (V, V)
        """
        # Normalize adjacency with degree
        deg = A.sum(dim=1)  # (V,)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1.0), -0.5)
        D = torch.diag(deg_inv_sqrt)
        A_norm = D @ A @ D  # (V,V)

        A_norm = A_norm.to(x.device)
        # Graph aggregation: (V,V) x (B*T,V,C) -> (B*T,V,C)
        x = torch.einsum("vw,bwc->bvc", A_norm, x)
        x = self.lin(x)
        return x


class GeometryAwareGCN(nn.Module):
    """
    Input:  landmarks (B, T, 468, 3)
    Output: embedding (B, 128)

    Spatial: GraphConv on 468 nodes per frame.
    Temporal: 1D Conv over time.
    """
    def __init__(
        self,
        num_nodes: int = 468,
        in_channels: int = 3,
        hidden_channels: int = 64,
        out_dim: int = 128,
        temporal_kernel: int = 3,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        A = build_face_mesh_adjacency(num_nodes)
        self.register_buffer("A", A)

        self.gcn1 = GraphConv(in_channels, hidden_channels)
        self.gcn2 = GraphConv(hidden_channels, hidden_channels)
        self.gcn3 = GraphConv(hidden_channels, hidden_channels)

        # Temporal aggregation: operate on pooled node features per frame
        padding = temporal_kernel // 2
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=temporal_kernel, padding=padding),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_channels, out_dim, kernel_size=temporal_kernel, padding=padding),
            nn.ReLU(inplace=True),
        )

        self.out = nn.Linear(out_dim, out_dim)

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        """
        landmarks: (B, T, V, 3)
        returns:   (B, 128)
        """
        B, T, V, C = landmarks.shape
        x = landmarks.view(B * T, V, C)  # (B*T, V, 3)

        x = self.gcn1(x, self.A)
        x = F.relu(x, inplace=True)
        x = self.gcn2(x, self.A)
        x = F.relu(x, inplace=True)
        x = self.gcn3(x, self.A)
        x = F.relu(x, inplace=True)  # (B*T, V, H)

        # Pool nodes -> per-frame vector
        x = x.mean(dim=1)  # (B*T, H)
        x = x.view(B, T, -1)  # (B, T, H)

        # Temporal conv expects (B, H, T)
        x = x.permute(0, 2, 1).contiguous()
        x = self.temporal(x)  # (B, out_dim, T)
        x = x.mean(dim=2)  # global average over time -> (B, out_dim)
        x = self.out(x)
        return x




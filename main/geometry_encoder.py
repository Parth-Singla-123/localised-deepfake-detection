import torch
import torch.nn as nn

class STGCNLayer(nn.Module):
    """
    Simple ST-GCN layer:
    - x has shape (B, C, T, V)
    - A is adjacency (V, V)
    """
    def __init__(self, in_channels, out_channels, num_nodes, A=None, stride=1):
        super().__init__()
        if A is None:
            # Identity adjacency as a placeholder; can be replaced with a proper
            # MediaPipe FaceMesh graph.
            A = torch.eye(num_nodes)
        self.register_buffer("A", A)  # not trainable

        self.theta = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, 1),
            stride=(stride, 1),
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, C, T, V)
        # Graph convolution: aggregate neighbors via A
        x = torch.einsum('bctv,vw->bctw', x, self.A)  # (B, C, T, V)
        x = self.theta(x)  # (B, C_out, T, V)
        x = self.bn(x)
        x = self.relu(x)
        return x


class GeometryEncoder3D(nn.Module):
    """
    Encodes 3D landmarks (T, 468, 3) into a single embedding vector (B, D).
    You can think of it as ST-GCN + global pooling + linear.
    """
    def __init__(self, num_nodes=468, in_channels=3, hidden_channels=64, embed_dim=768):
        super().__init__()
        self.num_nodes = num_nodes

        self.layer1 = STGCNLayer(in_channels, hidden_channels, num_nodes)
        self.layer2 = STGCNLayer(hidden_channels, hidden_channels, num_nodes)
        self.layer3 = STGCNLayer(hidden_channels, hidden_channels, num_nodes)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # pool over (T, V)
        self.fc = nn.Linear(hidden_channels, embed_dim)

    def forward(self, landmarks):
        """
        landmarks: (B, T, V, C) with C=3
        """
        # (B, T, V, C) -> (B, C, T, V)
        x = landmarks.permute(0, 3, 1, 2).contiguous()
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        # Global average pool over time and nodes -> (B, C_out, 1, 1)
        x = self.pool(x)
        x = x.squeeze(-1).squeeze(-1)  # (B, C_out)
        x = self.fc(x)  # (B, embed_dim)
        return x
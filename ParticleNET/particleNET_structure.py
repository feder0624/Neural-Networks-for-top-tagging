import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------- #
# -------------- # Distance matrix # -------------- #
# ------------------------------------------------- #


def distance_matrix(A, B):
    """
    Compute the distance matrix between two sets of points

    Parameters
    ----------
    A : `torch.tensor`
    First set of points (batch_size, num_points, num_features)
    B : `torch.tensor`
        Second set of points (batch_size, num_points, num_features)

    Returns
    -------
    `torch.Tensor`
    Distance matrix (batch_size, num_points, num_points)
    """
    rA =  (A**2).sum(dim=2, keepdim=True)
    rB = (B**2).sum(dim=2, keepdim=True)
    m = torch.bmm(A, B.transpose(1,2))
    dist = rA - 2*m + rB.transpose(1,2)

    return dist


# ---------------------------------------------------- #
# -------------- # KNN implementation # -------------- #
# ---------------------------------------------------- #


def knn(features, idx):
    """
    Compute the k-nearest neighbors of a set of points.

    Parameters
    ----------
    features : `torch.Tensor`
    Set of points (batch_size, num_points, num_features)
    idx : `torch.Tensor`
    Indices of the k-nearest neighbors (batch_size, num_points, k)

    Returns
    -------
    `torch.Tensor`
    k-nearest neighbors (batch_size, num_points, k, num_features)

    """
    B, N, K =idx.size()
    F = features.size(2)
    idx_base = torch.arange(0, B, device=features.device).view(-1, 1, 1) * N
    idx = idx + idx_base  # (B, N, K)
    idx = idx.view(-1)

    features_flat = features.contiguous().view(B * N, F)
    knn_features = features_flat[idx]  # (B*N*K, F)
    knn_features = knn_features.view(B, N, K, F)

    return knn_features


# -------------------------------------------------------- #
# -------------- # Edge convolution layer # -------------- #
# -------------------------------------------------------- #


class EdgeConvolution(nn.Module):
    """
    Edge Convolution layer for ParticleNet.

    Parameters
    ----------
    in_channels : `int`
        Number of input channels.
    out_channels : list[`int`]
        Number of output channels for each convolutional layer.
    k : `int`
        Number of nearest neighbors to consider.

    """
    def __init__(self, in_channels, out_channels, k=16):
        super().__init__()
        self.k = k

        layers = []
        last_c = 2 * in_channels
        for out_c in out_channels:
            layers.append(nn.Conv2d(last_c, out_c, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU())
            last_c = out_c

        self.mlp = nn.Sequential(*layers)

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[-1], kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels[-1])
        )

    def forward(self, x, pos):
        """
        Forward pass of the edge convolution layer.

        Parameters
        ----------
        x : `torch.Tensor`
            Input features (batch_size, num_points, num_features).
        pos : `torch.Tensor`
            Positions of the points (batch_size, num_points, 3).

        Returns:
        --------
        `torch.Tensor`
            Output of the edge convolution layer (batch_size, num_points, num_features).
        """

        D = distance_matrix(pos, pos)
        _, idx = torch.topk(-D, k=self.k + 1, dim=-1)
        idx = idx[:, :, 1:]

        knn_x = knn(x, idx)
        x_i = x.unsqueeze(2).expand(-1, -1, self.k, -1)
        edge_feature = torch.cat([x_i, knn_x - x_i], dim=-1)
        edge_feature = edge_feature.permute(0, 3, 1, 2)

        mlp_out = self.mlp(edge_feature)
        mlp_out = mlp_out.mean(dim=-1)

        sc = self.shortcut(x.permute(0, 2, 1).unsqueeze(-1))

        sc = sc.squeeze(-1)

        return F.relu(mlp_out + sc).permute(0, 2, 1)
    

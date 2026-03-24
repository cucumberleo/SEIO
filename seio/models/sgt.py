from typing import Tuple

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NodeLevelAttention(nn.Module):
    """Node-level attention in SGT.

    t^n_ij = [h^n_i, h^n_j, h^e_ij]
    s^n_ij = W^n_s(t^n_ij)
    h^n_i <- sum_j s^n_ij * W^n_v(h^n_j)
    """

    def __init__(self, dim: int, attn_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.value = nn.Linear(dim, dim)
        self.gate = nn.Sequential(
            nn.Linear(dim * 3, attn_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_hidden_dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, node_feat: torch.Tensor, edge_feat: torch.Tensor, node_valid: torch.Tensor) -> torch.Tensor:
        # node_feat: [B, N, D]
        # edge_feat: [B, N, N, D]
        # node_valid: [B, N]
        bsz, num_nodes, dim = node_feat.shape
        valid = node_valid > 0.5
        pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
        eye = torch.eye(num_nodes, device=node_feat.device, dtype=torch.bool).unsqueeze(0)
        pair_valid = pair_valid & ~eye

        value = self.value(node_feat)  # [B, N, D]
        out = torch.zeros_like(node_feat)

        for i in range(num_nodes):
            h_i = node_feat[:, i]  # [B, D]
            message = torch.zeros(bsz, dim, device=node_feat.device, dtype=node_feat.dtype)
            for j in range(num_nodes):
                cur_valid = pair_valid[:, i, j]
                if not cur_valid.any():
                    continue

                triplet = torch.cat([h_i, node_feat[:, j], edge_feat[:, i, j]], dim=-1)  # [B, 3D]
                gate = self.gate(triplet)  # [B, D]
                message = message + gate * value[:, j] * cur_valid.unsqueeze(-1)

            out[:, i] = message

        return out * valid.unsqueeze(-1).to(node_feat.dtype)


class EdgeLevelAttention(nn.Module):
    """Edge-level attention in SGT.

    t^e_ij,kl = [h^e_ij, h^e_kl, shared_node]
    shared_node = h^n_i if k == i else h^n_j if l == j
    h^e_ij <- sum_(k,l) s^e_ij,kl * W^e_v(h^e_kl)
    """

    def __init__(self, dim: int, attn_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.value = nn.Linear(dim, dim)
        self.gate = nn.Sequential(
            nn.Linear(dim * 3, attn_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_hidden_dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, node_feat: torch.Tensor, edge_feat: torch.Tensor, node_valid: torch.Tensor) -> torch.Tensor:
        # node_feat: [B, N, D]
        # edge_feat: [B, N, N, D]
        # node_valid: [B, N]
        bsz, num_nodes, _, dim = edge_feat.shape
        valid = node_valid > 0.5
        pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
        eye = torch.eye(num_nodes, device=edge_feat.device, dtype=torch.bool).unsqueeze(0)
        pair_valid = pair_valid & ~eye

        value = self.value(edge_feat)  # [B, N, N, D]
        out = torch.zeros_like(edge_feat)

        for i in range(num_nodes):
            for j in range(num_nodes):
                cur_valid = pair_valid[:, i, j]
                if not cur_valid.any():
                    continue

                message = torch.zeros(bsz, dim, device=edge_feat.device, dtype=edge_feat.dtype)

                for l in range(num_nodes):
                    if l == j:
                        continue
                    shared_valid = cur_valid & pair_valid[:, i, l]
                    if not shared_valid.any():
                        continue

                    triplet = torch.cat([edge_feat[:, i, j], edge_feat[:, i, l], node_feat[:, i]], dim=-1)  # [B, 3D]
                    gate = self.gate(triplet)  # [B, D]
                    message = message + gate * value[:, i, l] * shared_valid.unsqueeze(-1)

                for k in range(num_nodes):
                    if k == i:
                        continue
                    shared_valid = cur_valid & pair_valid[:, k, j]
                    if not shared_valid.any():
                        continue

                    triplet = torch.cat([edge_feat[:, i, j], edge_feat[:, k, j], node_feat[:, j]], dim=-1)  # [B, 3D]
                    gate = self.gate(triplet)  # [B, D]
                    message = message + gate * value[:, k, j] * shared_valid.unsqueeze(-1)

                out[:, i, j] = message

        return out * pair_valid.unsqueeze(-1).to(edge_feat.dtype)


class SGTLayer(nn.Module):
    def __init__(self, dim: int, attn_hidden_dim: int, ff_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.node_attn = NodeLevelAttention(dim=dim, attn_hidden_dim=attn_hidden_dim, dropout=dropout)
        self.edge_attn = EdgeLevelAttention(dim=dim, attn_hidden_dim=attn_hidden_dim, dropout=dropout)
        self.node_norm1 = nn.LayerNorm(dim)
        self.node_norm2 = nn.LayerNorm(dim)
        self.edge_norm1 = nn.LayerNorm(dim)
        self.edge_norm2 = nn.LayerNorm(dim)
        self.node_ffn = FeedForward(dim=dim, hidden_dim=ff_hidden_dim, dropout=dropout)
        self.edge_ffn = FeedForward(dim=dim, hidden_dim=ff_hidden_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        node_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # node_feat: [B, N, D]
        # edge_feat: [B, N, N, D]
        # node_valid: [B, N]
        node_mask = (node_valid > 0.5).unsqueeze(-1).to(node_feat.dtype)
        edge_mask = ((node_valid > 0.5).unsqueeze(2) & (node_valid > 0.5).unsqueeze(1)).unsqueeze(-1).to(edge_feat.dtype)
        eye = torch.eye(edge_feat.shape[1], device=edge_feat.device, dtype=edge_feat.dtype).view(1, edge_feat.shape[1], edge_feat.shape[2], 1)
        edge_mask = edge_mask * (1.0 - eye)

        node_delta = self.node_attn(node_feat, edge_feat, node_valid)
        node_feat = self.node_norm1(node_feat + self.dropout(node_delta))
        node_feat = self.node_norm2(node_feat + self.dropout(self.node_ffn(node_feat)))
        node_feat = node_feat * node_mask

        # Paper order: update nodes first, then use updated node features for edge update.
        edge_delta = self.edge_attn(node_feat, edge_feat, node_valid)
        edge_feat = self.edge_norm1(edge_feat + self.dropout(edge_delta))
        edge_feat = self.edge_norm2(edge_feat + self.dropout(self.edge_ffn(edge_feat)))
        edge_feat = edge_feat * edge_mask

        return node_feat, edge_feat


class SceneGraphTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 4,
        attn_hidden_dim: int = 512,
        ff_hidden_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SGTLayer(
                    dim=dim,
                    attn_hidden_dim=attn_hidden_dim,
                    ff_hidden_dim=ff_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        node_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # node_feat: [B, N, D]
        # edge_feat: [B, N, N, D]
        # node_valid: [B, N]
        for layer in self.layers:
            node_feat, edge_feat = layer(node_feat, edge_feat, node_valid)
        return node_feat, edge_feat

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sgt import SceneGraphTransformer


def build_spatial_relations(boxes: torch.Tensor, object_valid: torch.Tensor) -> torch.Tensor:
    """Build SG2Im-style 6-way spatial relations from bounding boxes.

    Args:
        boxes: [N, 4] or [B, N, 4] in normalized xyxy format.
        object_valid: [N] or [B, N] with 1 for valid nodes.

    Returns:
        relation_ids: [N, N] or [B, N, N], where
            0=left of, 1=right of, 2=above, 3=below, 4=inside, 5=surrounding.
    """

    squeeze = boxes.dim() == 2
    if squeeze:
        boxes = boxes.unsqueeze(0)
        object_valid = object_valid.unsqueeze(0)

    bsz, num_nodes, _ = boxes.shape
    rel = torch.zeros(bsz, num_nodes, num_nodes, dtype=torch.long, device=boxes.device)
    valid = object_valid > 0.5

    cx = 0.5 * (boxes[..., 0] + boxes[..., 2])  # [B, N]
    cy = 0.5 * (boxes[..., 1] + boxes[..., 3])  # [B, N]

    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                continue

            pair_valid = valid[:, i] & valid[:, j]
            if not pair_valid.any():
                continue

            inside = (
                (boxes[:, i, 0] >= boxes[:, j, 0])
                & (boxes[:, i, 1] >= boxes[:, j, 1])
                & (boxes[:, i, 2] <= boxes[:, j, 2])
                & (boxes[:, i, 3] <= boxes[:, j, 3])
            )
            surrounding = (
                (boxes[:, i, 0] <= boxes[:, j, 0])
                & (boxes[:, i, 1] <= boxes[:, j, 1])
                & (boxes[:, i, 2] >= boxes[:, j, 2])
                & (boxes[:, i, 3] >= boxes[:, j, 3])
            )

            dx = cx[:, j] - cx[:, i]
            dy = cy[:, j] - cy[:, i]

            relation = torch.where(
                inside & pair_valid,
                torch.full_like(rel[:, i, j], 4),
                torch.where(
                    surrounding & pair_valid,
                    torch.full_like(rel[:, i, j], 5),
                    torch.where(
                        dx.abs() >= dy.abs(),
                        torch.where(dx >= 0.0, torch.full_like(rel[:, i, j], 0), torch.full_like(rel[:, i, j], 1)),
                        torch.where(dy >= 0.0, torch.full_like(rel[:, i, j], 2), torch.full_like(rel[:, i, j], 3)),
                    ),
                ),
            )
            rel[:, i, j] = torch.where(pair_valid, relation, rel[:, i, j])

    return rel.squeeze(0) if squeeze else rel


def converse_relations(rel: torch.Tensor) -> torch.Tensor:
    converse = rel.clone()
    converse = torch.where(rel == 0, torch.full_like(converse, 1), converse)
    converse = torch.where(rel == 1, torch.full_like(converse, 0), converse)
    converse = torch.where(rel == 2, torch.full_like(converse, 3), converse)
    converse = torch.where(rel == 3, torch.full_like(converse, 2), converse)
    converse = torch.where(rel == 4, torch.full_like(converse, 5), converse)
    converse = torch.where(rel == 5, torch.full_like(converse, 4), converse)
    return converse


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp(min=1e-6)


def masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    num_classes = logits.shape[-1]
    loss = F.cross_entropy(logits.reshape(-1, num_classes), target.reshape(-1), reduction="none").view_as(target)
    return masked_mean(loss, mask)


class SGEBaselineModel(nn.Module):
    """SGE baseline with SGT backbone only.

    Inputs:
        object_input_ids: [B, N]
        relation_input_ids: [B, N, N]
        object_valid: [B, N]

    Outputs:
        object_logits: [B, N, C_o]
        relation_logits: [B, N, N, C_r]
    """

    def __init__(
        self,
        num_object_classes: int,
        num_relation_classes: int = 6,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_object_classes = num_object_classes
        self.num_relation_classes = num_relation_classes
        self.object_mask_token_id = num_object_classes
        self.relation_mask_token_id = num_relation_classes

        self.EO = nn.Embedding(num_object_classes + 1, hidden_dim)
        self.ER = nn.Embedding(num_relation_classes + 1, hidden_dim)
        self.backbone = SceneGraphTransformer(dim=hidden_dim, num_layers=num_layers, dropout=dropout)
        self.CO = nn.Linear(hidden_dim, num_object_classes)
        self.CR = nn.Linear(hidden_dim, num_relation_classes)
        self.EC = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        object_input_ids = batch["object_input_ids"].long()  # [B, N]
        relation_input_ids = batch["relation_input_ids"].long()  # [B, N, N]
        object_valid = batch["object_valid"].float()  # [B, N]

        node_feat = self.EO(object_input_ids)  # [B, N, D]
        edge_feat = self.ER(relation_input_ids)  # [B, N, N, D]
        node_feat, edge_feat = self.backbone(node_feat, edge_feat, object_valid)

        object_logits = self.CO(node_feat)  # [B, N, C_o]
        relation_logits = self.CR(edge_feat)  # [B, N, N, C_r]

        gt_rel_emb = self.ER(batch["relation_target_ids"].long().clamp(max=self.num_relation_classes - 1))  # [B, N, N, D]
        conv_logits = self.CR(self.EC(gt_rel_emb))  # [B, N, N, C_r]

        rel_prob = F.softmax(relation_logits, dim=-1)  # [B, N, N, C_r]
        soft_rel_emb = torch.matmul(rel_prob, self.ER.weight[: self.num_relation_classes])  # [B, N, N, D]
        sym_logits = self.CR(self.EC(soft_rel_emb))  # [B, N, N, C_r]

        return {
            "object_logits": object_logits,
            "relation_logits": relation_logits,
            "conv_logits": conv_logits,
            "sym_logits": sym_logits,
        }

    def compute_losses(
        self,
        batch: Dict[str, torch.Tensor],
        out: Dict[str, torch.Tensor],
        lambda_sym: float,
        lambda_conv: float,
    ) -> Dict[str, torch.Tensor]:
        object_target_ids = batch["object_target_ids"].long()  # [B, N]
        relation_target_ids = batch["relation_target_ids"].long()  # [B, N, N]
        converse_target_ids = batch["converse_target_ids"].long()  # [B, N, N]
        object_mask = batch["object_mask"].float()  # [B, N]
        relation_mask = batch["relation_mask"].float()  # [B, N, N]
        relation_valid = batch["relation_valid"].float()  # [B, N, N]

        object_ce = masked_ce(out["object_logits"], object_target_ids, object_mask)
        relation_ce = masked_ce(out["relation_logits"], relation_target_ids, relation_mask)
        l_sge = object_ce + relation_ce

        l_conv = masked_ce(out["conv_logits"], converse_target_ids, relation_valid)
        l_sym = masked_ce(out["sym_logits"], converse_target_ids, relation_valid)
        total = l_sge + lambda_sym * l_sym + lambda_conv * l_conv

        object_pred = out["object_logits"].argmax(dim=-1)
        relation_pred = out["relation_logits"].argmax(dim=-1)
        object_acc = masked_mean((object_pred == object_target_ids).float(), object_mask)
        relation_acc = masked_mean((relation_pred == relation_target_ids).float(), relation_mask)

        return {
            "total": total,
            "l_sge": l_sge,
            "l_obj": object_ce,
            "l_rel": relation_ce,
            "l_sym": l_sym,
            "l_conv": l_conv,
            "obj_acc": object_acc,
            "rel_acc": relation_acc,
        }

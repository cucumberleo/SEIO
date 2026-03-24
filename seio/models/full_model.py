from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvEncoder
from .discriminators import AlignmentDiscriminators
from .layout_to_image import LayoutToImageModule
from .shadow_extractor import ShadowExtractionModule
from .sgt import SceneGraphTransformer


def align_tensor_to_module(tensor: torch.Tensor, module: nn.Module) -> torch.Tensor:
    ref_param = next(module.parameters())
    return tensor.to(device=ref_param.device, dtype=ref_param.dtype)


def tensor_stats(tensor: torch.Tensor) -> str:
    finite = torch.isfinite(tensor)
    has_nan = bool(torch.isnan(tensor).any().item())
    has_inf = bool(torch.isinf(tensor).any().item())
    if finite.any():
        finite_values = tensor[finite]
        min_value = float(finite_values.min().item())
        max_value = float(finite_values.max().item())
    else:
        min_value = float("nan")
        max_value = float("nan")
    return f"min={min_value:.6f}, max={max_value:.6f}, has_nan={has_nan}, has_inf={has_inf}"


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    x1 = torch.max(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.max(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.min(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.min(boxes1[..., 3], boxes2[..., 3])

    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    area1 = (boxes1[..., 2] - boxes1[..., 0]).clamp(min=0.0) * (boxes1[..., 3] - boxes1[..., 1]).clamp(min=0.0)
    area2 = (boxes2[..., 2] - boxes2[..., 0]).clamp(min=0.0) * (boxes2[..., 3] - boxes2[..., 1]).clamp(min=0.0)
    union = area1 + area2 - inter
    return inter / union.clamp(min=1e-6)


def build_spatial_relations(boxes: torch.Tensor, node_valid: torch.Tensor) -> torch.Tensor:
    bsz, num_nodes, _ = boxes.shape
    rel = torch.zeros(bsz, num_nodes, num_nodes, dtype=torch.long, device=boxes.device)
    valid = node_valid > 0.5

    cx = 0.5 * (boxes[..., 0] + boxes[..., 2])
    cy = 0.5 * (boxes[..., 1] + boxes[..., 3])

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
                torch.full_like(rel[:, i, j], 5),
                torch.where(
                    surrounding & pair_valid,
                    torch.full_like(rel[:, i, j], 6),
                    torch.where(
                        dx.abs() >= dy.abs(),
                        torch.where(dx >= 0.0, torch.full_like(rel[:, i, j], 1), torch.full_like(rel[:, i, j], 2)),
                        torch.where(dy >= 0.0, torch.full_like(rel[:, i, j], 3), torch.full_like(rel[:, i, j], 4)),
                    ),
                ),
            )
            rel[:, i, j] = torch.where(pair_valid, relation, rel[:, i, j])

    return rel


def converse_relations(rel: torch.Tensor) -> torch.Tensor:
    converse = rel.clone()
    converse = torch.where(rel == 1, torch.full_like(converse, 2), converse)
    converse = torch.where(rel == 2, torch.full_like(converse, 1), converse)
    converse = torch.where(rel == 3, torch.full_like(converse, 4), converse)
    converse = torch.where(rel == 4, torch.full_like(converse, 3), converse)
    converse = torch.where(rel == 5, torch.full_like(converse, 6), converse)
    converse = torch.where(rel == 6, torch.full_like(converse, 5), converse)
    return converse


def build_disparities(boxes: torch.Tensor, node_valid: torch.Tensor) -> torch.Tensor:
    valid = (node_valid > 0.5).unsqueeze(1) & (node_valid > 0.5).unsqueeze(2)
    width = (boxes[..., 2] - boxes[..., 0]).clamp(min=1e-6)
    height = (boxes[..., 3] - boxes[..., 1]).clamp(min=1e-6)
    cx = 0.5 * (boxes[..., 0] + boxes[..., 2])
    cy = 0.5 * (boxes[..., 1] + boxes[..., 3])

    dx = cx.unsqueeze(2) - cx.unsqueeze(1)
    dy = cy.unsqueeze(2) - cy.unsqueeze(1)
    dw = torch.log(width.unsqueeze(2) / width.unsqueeze(1))
    dh = torch.log(height.unsqueeze(2) / height.unsqueeze(1))
    disp = torch.stack([dx, dy, dw, dh], dim=-1)
    return disp * valid.unsqueeze(-1).to(boxes.dtype)


def boxes_to_masks(boxes: torch.Tensor, valid: torch.Tensor, height: int, width: int) -> torch.Tensor:
    bsz, num_boxes, _ = boxes.shape
    masks = torch.zeros(bsz, num_boxes, height, width, device=boxes.device, dtype=boxes.dtype)
    for b in range(bsz):
        for i in range(num_boxes):
            if valid[b, i] < 0.5:
                continue
            x1, y1, x2, y2 = boxes[b, i]
            xx1 = int(torch.clamp(x1 * width, 0, width - 1).item())
            yy1 = int(torch.clamp(y1 * height, 0, height - 1).item())
            xx2 = max(xx1 + 1, int(torch.clamp(x2 * width, 1, width).item()))
            yy2 = max(yy1 + 1, int(torch.clamp(y2 * height, 1, height).item()))
            masks[b, i, yy1:yy2, xx1:xx2] = 1.0
    return masks


def tokenize_boxes(feat: torch.Tensor, boxes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    masks = boxes_to_masks(boxes, valid, feat.shape[-2], feat.shape[-1])
    tokens = []
    for b in range(feat.shape[0]):
        cur = []
        for i in range(masks.shape[1]):
            if valid[b, i] < 0.5:
                cur.append(torch.zeros(feat.shape[1], device=feat.device, dtype=feat.dtype))
                continue
            weight = masks[b, i]
            denom = weight.sum().clamp(min=1.0)
            cur.append((feat[b] * weight.unsqueeze(0)).sum(dim=(-2, -1)) / denom)
        tokens.append(torch.stack(cur, dim=0))
    return torch.stack(tokens, dim=0)


class SceneGraphExpansionModule(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_dim: int,
        num_relations: int,
        num_layers: int,
        attn_hidden_dim: int,
        ff_hidden_dim: int,
        dropout: float,
        use_shadow: bool,
    ) -> None:
        super().__init__()
        self.null_obj_id = num_classes
        self.mask_obj_id = num_classes + 1
        self.num_relations = num_relations
        self.use_shadow = use_shadow

        self.obj_emb = nn.Embedding(self.mask_obj_id + 1, hidden_dim)
        self.rel_emb = nn.Embedding(num_relations, hidden_dim)
        self.shadow_proj = (
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            if use_shadow
            else None
        )
        self.sgt = SceneGraphTransformer(
            dim=hidden_dim,
            num_layers=num_layers,
            attn_hidden_dim=attn_hidden_dim,
            ff_hidden_dim=ff_hidden_dim,
            dropout=dropout,
        )
        self.obj_head = nn.Linear(hidden_dim, self.null_obj_id + 1)
        self.rel_head = nn.Linear(hidden_dim, num_relations)
        self.converse_converter = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor], shadow_out: Optional[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        ref_param = self.obj_emb.weight
        visible_valid = batch["visible_valid"].to(device=ref_param.device, dtype=ref_param.dtype)
        hidden_valid = batch["hidden_valid"].to(device=ref_param.device, dtype=ref_param.dtype)
        visible_cls = batch["visible_cls"].to(device=ref_param.device).long().clamp(min=0, max=self.null_obj_id)
        hidden_cls = batch["hidden_cls"].to(device=ref_param.device).long().clamp(min=0, max=self.null_obj_id)

        node_valid = torch.cat([visible_valid, hidden_valid], dim=1)
        hidden_mask = torch.cat([torch.zeros_like(visible_valid), hidden_valid], dim=1)
        full_boxes = torch.cat([batch["visible_boxes"], batch["hidden_boxes"]], dim=1).to(
            device=ref_param.device,
            dtype=ref_param.dtype,
        )
        full_obj = torch.cat([visible_cls, hidden_cls], dim=1)

        input_obj = full_obj.clone()
        input_obj[:, visible_valid.shape[1] :] = torch.where(
            hidden_valid > 0.5,
            torch.full_like(hidden_cls, self.mask_obj_id),
            torch.full_like(hidden_cls, self.null_obj_id),
        )
        input_obj = torch.where(node_valid > 0.5, input_obj, torch.full_like(input_obj, self.null_obj_id))

        relation_target = build_spatial_relations(full_boxes, node_valid)
        pair_valid = (node_valid > 0.5).unsqueeze(1) & (node_valid > 0.5).unsqueeze(2)
        hidden_pair = ((hidden_mask > 0.5).unsqueeze(1) | (hidden_mask > 0.5).unsqueeze(2)) & pair_valid
        eye = torch.eye(node_valid.shape[1], device=node_valid.device, dtype=torch.bool).unsqueeze(0)
        hidden_pair = hidden_pair & ~eye

        relation_input = relation_target.masked_fill(hidden_pair, 0)
        node_feat = self.obj_emb(input_obj)
        if self.use_shadow and shadow_out is not None and self.shadow_proj is not None:
            hidden_shadow_tokens = align_tensor_to_module(shadow_out["hidden_shadow_tokens"], self.shadow_proj)
            node_feat[:, visible_valid.shape[1] :] = node_feat[:, visible_valid.shape[1] :] + self.shadow_proj(
                hidden_shadow_tokens
            ) * hidden_valid.unsqueeze(-1)

        edge_feat = self.rel_emb(relation_input)
        node_feat, edge_feat = self.sgt(node_feat, edge_feat, node_valid)

        converse_target = relation_target.transpose(1, 2)
        converse_mask = (pair_valid & ~eye) & (relation_target > 0)

        return {
            "sgt_node_features": node_feat,
            "sgt_edge_features": edge_feat,
            "pred_object_logits": self.obj_head(node_feat),
            "pred_relation_logits": self.rel_head(edge_feat),
            "pred_converse_relation_logits": self.rel_head(self.converse_converter(edge_feat)),
            "sg_object_target": full_obj,
            "sg_object_mask": hidden_mask,
            "sg_relation_target": relation_target,
            "sg_relation_mask": hidden_pair,
            "sg_converse_target": converse_target,
            "sg_converse_mask": converse_mask.float(),
            "graph_input_relations": relation_input,
            "graph_hidden_mask": hidden_mask,
            "graph_full_boxes": full_boxes,
            "graph_node_valid": node_valid,
        }


class GraphToLayoutModule(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_dim: int,
        num_relations: int,
        num_layers: int,
        attn_hidden_dim: int,
        ff_hidden_dim: int,
        dropout: float,
        use_shadow: bool,
    ) -> None:
        super().__init__()
        self.null_obj_id = num_classes
        self.use_shadow = use_shadow

        self.obj_emb = nn.Embedding(self.null_obj_id + 1, hidden_dim)
        self.rel_emb = nn.Embedding(num_relations, hidden_dim)
        self.box_emb = nn.Linear(4, hidden_dim)
        self.disp_emb = nn.Linear(4, hidden_dim)
        self.visual_encoder = ConvEncoder(3, hidden_dim, depth=3)
        self.shadow_proj = (
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            if use_shadow
            else None
        )
        self.sgt = SceneGraphTransformer(
            dim=hidden_dim,
            num_layers=num_layers,
            attn_hidden_dim=attn_hidden_dim,
            ff_hidden_dim=ff_hidden_dim,
            dropout=dropout,
        )
        self.box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid(),
        )
        self.disp_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )
        self._logged_invalid_boxes = False

    def _run_box_head_fp32(self, node_feat: torch.Tensor) -> torch.Tensor:
        # Keep bbox regression numerically stable under DeepSpeed fp16.
        hidden = F.linear(
            node_feat.float(),
            self.box_head[0].weight.float(),
            None if self.box_head[0].bias is None else self.box_head[0].bias.float(),
        )
        hidden = F.silu(hidden)
        logits = F.linear(
            hidden,
            self.box_head[2].weight.float(),
            None if self.box_head[2].bias is None else self.box_head[2].bias.float(),
        )
        return torch.sigmoid(logits)

    def _maybe_log_invalid_boxes(
        self,
        batch: Dict[str, torch.Tensor],
        node_feat: torch.Tensor,
        pred_boxes_all: torch.Tensor,
        pred_full_boxes: torch.Tensor,
    ) -> None:
        if self._logged_invalid_boxes or torch.isfinite(pred_full_boxes).all():
            return

        self._logged_invalid_boxes = True
        print("[GraphToLayoutModule] Invalid boxes detected after bbox regression.")
        print(f"[GraphToLayoutModule] node_feat stats: {tensor_stats(node_feat)}")
        print(f"[GraphToLayoutModule] bbox_head stats: {tensor_stats(pred_boxes_all)}")
        invalid_entries = torch.nonzero(~torch.isfinite(pred_full_boxes).all(dim=-1), as_tuple=False)
        for entry in invalid_entries[:8]:
            batch_idx, object_idx = entry.tolist()
            box_value = pred_full_boxes[batch_idx, object_idx].detach().float().cpu().tolist()
            print(
                f"[GraphToLayoutModule] sample={batch_idx} object={object_idx} "
                f"box={box_value}"
            )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        sge_out: Dict[str, torch.Tensor],
        shadow_out: Optional[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        box_ref = self.box_emb.weight
        visible_valid = batch["visible_valid"].to(device=box_ref.device, dtype=box_ref.dtype)
        hidden_valid = batch["hidden_valid"].to(device=box_ref.device, dtype=box_ref.dtype)
        visible_len = visible_valid.shape[1]

        node_valid = sge_out["graph_node_valid"]
        hidden_mask = sge_out["graph_hidden_mask"] > 0.5
        full_boxes = sge_out["graph_full_boxes"].to(device=box_ref.device, dtype=box_ref.dtype)
        full_obj = sge_out["sg_object_target"]

        input_boxes = full_boxes.clone()
        input_boxes[:, visible_len:] = 0.0

        object_feat = self.obj_emb(full_obj.clamp(max=self.null_obj_id))
        object_probs = F.softmax(sge_out["pred_object_logits"], dim=-1)
        soft_object_feat = torch.matmul(object_probs, self.obj_emb.weight[: self.null_obj_id + 1])
        object_feat = torch.where(hidden_mask.unsqueeze(-1), soft_object_feat, object_feat)

        visible_only_valid = torch.cat([visible_valid, torch.zeros_like(hidden_valid)], dim=1)
        observed_image = align_tensor_to_module(batch["observed_image"], self.visual_encoder)
        image_feat = self.visual_encoder(observed_image)
        visual_tokens = tokenize_boxes(image_feat, input_boxes, visible_only_valid)

        node_feat = object_feat + self.box_emb(input_boxes) + visual_tokens
        if self.use_shadow and shadow_out is not None and self.shadow_proj is not None:
            hidden_shadow_tokens = align_tensor_to_module(shadow_out["hidden_shadow_tokens"], self.shadow_proj)
            node_feat[:, visible_len:] = node_feat[:, visible_len:] + self.shadow_proj(hidden_shadow_tokens) * hidden_valid.unsqueeze(-1)

        pair_valid = (node_valid > 0.5).unsqueeze(1) & (node_valid > 0.5).unsqueeze(2)
        eye = torch.eye(node_valid.shape[1], device=node_valid.device, dtype=torch.bool).unsqueeze(0)
        hidden_pair = (((hidden_mask).unsqueeze(1) | (hidden_mask).unsqueeze(2)) & pair_valid) & ~eye
        edge_mask = hidden_pair.unsqueeze(-1)

        known_rel_feat = self.rel_emb(sge_out["graph_input_relations"])
        soft_rel_feat = torch.matmul(F.softmax(sge_out["pred_relation_logits"], dim=-1), self.rel_emb.weight)
        rel_feat = torch.where(edge_mask, soft_rel_feat, known_rel_feat)

        target_disparities = build_disparities(full_boxes, node_valid)
        input_disparities = build_disparities(input_boxes, node_valid).masked_fill(edge_mask, 0.0)
        edge_feat = rel_feat + self.disp_emb(input_disparities)

        node_feat, edge_feat = self.sgt(node_feat, edge_feat, node_valid)

        pred_boxes_all = self._run_box_head_fp32(node_feat)
        pred_boxes_all = torch.nan_to_num(pred_boxes_all, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        pred_boxes_all = torch.where(node_valid.unsqueeze(-1) > 0.5, pred_boxes_all, torch.zeros_like(pred_boxes_all))
        pred_full_boxes = torch.where(hidden_mask.unsqueeze(-1), pred_boxes_all.to(dtype=full_boxes.dtype), full_boxes)
        self._maybe_log_invalid_boxes(batch, node_feat, pred_boxes_all, pred_full_boxes)
        pred_full_boxes = torch.nan_to_num(pred_full_boxes, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        pred_full_boxes = torch.where(node_valid.unsqueeze(-1) > 0.5, pred_full_boxes, torch.zeros_like(pred_full_boxes))
        pred_disparities = self.disp_head(edge_feat)

        return {
            "layout_node_features": node_feat,
            "pred_boxes_all": pred_boxes_all,
            "pred_full_boxes": pred_full_boxes,
            "pred_hidden_boxes": pred_full_boxes[:, visible_len:],
            "pred_disparities": pred_disparities,
            "target_disparities": target_disparities,
            "layout_relation_mask": hidden_pair.float(),
            "layout_hidden_mask": hidden_mask.float(),
            "layout_box_target": full_boxes,
            "hidden_box_iou": box_iou(
                pred_full_boxes[:, visible_len:],
                batch["hidden_boxes"].to(device=pred_full_boxes.device, dtype=pred_full_boxes.dtype),
            ),
        }


class SGTOutpaintingModel(nn.Module):
    """SGT baseline and shadow-enhanced SGT+ plug-in under one interface."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int,
        image_size: int,
        shadow_iters: int,
        num_relations: int = 7,
        sgt_layers: int = 4,
        sgt_attn_hidden_dim: int = 512,
        sgt_ff_hidden_dim: int = 2048,
        dropout: float = 0.1,
        variant: str = "sgt_plus",
        use_alignment_disc: bool = True,
        l2i_diffusion_steps: int = 1000,
        l2i_sample_steps: int = 25,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.use_shadow = variant.lower() in {"sgt_plus", "seio", "shadow"}
        self.use_alignment_disc = use_alignment_disc and self.use_shadow

        self.shadow = ShadowExtractionModule(dim=hidden_dim, iters=shadow_iters) if self.use_shadow else None
        self.scene_graph = SceneGraphExpansionModule(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_relations=num_relations,
            num_layers=sgt_layers,
            attn_hidden_dim=sgt_attn_hidden_dim,
            ff_hidden_dim=sgt_ff_hidden_dim,
            dropout=dropout,
            use_shadow=self.use_shadow,
        )
        self.layout = GraphToLayoutModule(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_relations=num_relations,
            num_layers=sgt_layers,
            attn_hidden_dim=sgt_attn_hidden_dim,
            ff_hidden_dim=sgt_ff_hidden_dim,
            dropout=dropout,
            use_shadow=self.use_shadow,
        )
        self.generator = LayoutToImageModule(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            image_size=image_size,
            use_shadow=self.use_shadow,
            diffusion_steps=l2i_diffusion_steps,
            sample_steps=l2i_sample_steps,
        )
        self.discriminators = (
            AlignmentDiscriminators(num_timesteps=l2i_diffusion_steps) if self.use_alignment_disc else None
        )

    def _empty_shadow(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        hidden_valid = batch["hidden_valid"]
        visible_valid = batch["visible_valid"]
        hidden_tokens = torch.zeros(
            hidden_valid.shape[0],
            hidden_valid.shape[1],
            self.layout.box_emb.out_features,
            device=hidden_valid.device,
            dtype=batch["full_image"].dtype,
        )
        visible_tokens = torch.zeros(
            visible_valid.shape[0],
            visible_valid.shape[1],
            self.layout.box_emb.out_features,
            device=visible_valid.device,
            dtype=batch["full_image"].dtype,
        )
        return {
            "visible_shadow_tokens": visible_tokens,
            "hidden_shadow_tokens": hidden_tokens,
            "hidden_shadow_valid": hidden_valid,
            "hidden_shadow_masks": torch.zeros(
                hidden_valid.shape[0],
                hidden_valid.shape[1],
                batch["full_image"].shape[-2],
                batch["full_image"].shape[-1],
                device=hidden_valid.device,
                dtype=batch["full_image"].dtype,
            ),
            "illum_tokens": hidden_tokens,
        }

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        shadow_out = self.shadow(batch) if self.shadow is not None else self._empty_shadow(batch)
        sge_out = self.scene_graph(batch, shadow_out if self.use_shadow else None)
        layout_out = self.layout(batch, sge_out, shadow_out if self.use_shadow else None)
        image_out = self.generator(batch, sge_out, layout_out, shadow_out if self.use_shadow else None)

        out = {**shadow_out, **sge_out, **layout_out, **image_out}
        if self.discriminators is not None:
            semantic_mask = (image_out["layout_map"].sum(dim=1, keepdim=True) > 0).float()
            observed_shadow = (batch.get("shadow_detector_mask", batch["shadow_mask"]) > 0.5).float()
            hidden_shadow = (shadow_out["hidden_shadow_masks"].max(dim=1, keepdim=True).values > 0.0).float()
            shadow_union = torch.clamp(observed_shadow + hidden_shadow, 0.0, 1.0)
            local_mask = torch.clamp(batch["unobserved_mask"] + hidden_shadow, 0.0, 1.0)
            global_mask = torch.clamp(semantic_mask + shadow_union, 0.0, 1.0)
            out.update(
                self.discriminators(
                    real=image_out.get("disc_real_image", batch["full_image"]),
                    fake=image_out.get("disc_fake_image", image_out["pred_image"]),
                    fake_detached=image_out.get("disc_fake_image_detached", image_out["pred_image"].detach()),
                    local_mask=local_mask,
                    global_mask=global_mask,
                    timestep=image_out.get("disc_timestep"),
                )
            )
        return out


class SEIOModel(SGTOutpaintingModel):
    """Backward-compatible alias pointing to the SGT+ configuration."""

    def __init__(self, num_classes: int, hidden_dim: int, image_size: int, shadow_iters: int):
        super().__init__(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            image_size=image_size,
            shadow_iters=shadow_iters,
            variant="sgt_plus",
            use_alignment_disc=True,
        )


def build_model(cfg) -> SGTOutpaintingModel:
    return SGTOutpaintingModel(
        num_classes=cfg.model.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        image_size=cfg.model.image_size,
        shadow_iters=cfg.model.shadow_iters,
        num_relations=cfg.model.num_relations,
        sgt_layers=cfg.model.sgt_layers,
        sgt_attn_hidden_dim=int(cfg.model.get("sgt_attn_hidden_dim", 512)),
        sgt_ff_hidden_dim=int(cfg.model.get("sgt_ff_hidden_dim", 2048)),
        dropout=cfg.model.dropout,
        variant=cfg.model.variant,
        use_alignment_disc=cfg.model.use_alignment_disc,
        l2i_diffusion_steps=int(cfg.model.get("l2i_diffusion_steps", 1000)),
        l2i_sample_steps=int(cfg.model.get("l2i_sample_steps", 25)),
    )

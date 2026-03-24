from typing import Dict

import torch
import torch.nn.functional as F

from .models.discriminators import AlignmentDiscriminators
from .models.full_model import box_iou


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp(min=1e-6)


def masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    num_classes = logits.shape[-1]
    loss = F.cross_entropy(logits.reshape(-1, num_classes), target.reshape(-1), reduction="none").view_as(target)
    return masked_mean(loss, mask)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = (pred - target).abs().sum(dim=-1)
    return masked_mean(loss, mask)


def masked_iou_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean(1.0 - box_iou(pred, target), mask)


def build_losses(batch: Dict[str, torch.Tensor], out: Dict[str, torch.Tensor], weights: Dict[str, float]) -> Dict[str, torch.Tensor]:
    recon = out["diffusion_loss"] if "diffusion_loss" in out else F.l1_loss(out["pred_image"], batch["full_image"])
    sg_obj = masked_ce(out["pred_object_logits"], out["sg_object_target"], out["sg_object_mask"])
    sg_rel = masked_ce(out["pred_relation_logits"], out["sg_relation_target"], out["sg_relation_mask"])
    sg_sym = masked_ce(out["pred_converse_relation_logits"], out["sg_converse_target"], out["sg_converse_mask"])
    bbox_l1 = masked_l1(out["pred_hidden_boxes"], batch["hidden_boxes"], batch["hidden_valid"])
    bbox_iou = masked_iou_loss(out["pred_hidden_boxes"], batch["hidden_boxes"], batch["hidden_valid"])
    disp = masked_l1(out["pred_disparities"], out["target_disparities"], out["layout_relation_mask"])

    base_loss = (
        weights["lambda_recon"] * recon
        + weights["lambda_sg_obj"] * sg_obj
        + weights["lambda_sg_rel"] * sg_rel
        + weights["lambda_sg_sym"] * sg_sym
        + weights["lambda_bbox_l1"] * bbox_l1
        + weights["lambda_bbox_iou"] * bbox_iou
        + weights["lambda_disp"] * disp
    )

    if "real_local_logit" in out:
        d_local = AlignmentDiscriminators.ls_d_loss(out["real_local_logit"], out["fake_local_logit"])
        d_global = AlignmentDiscriminators.ls_d_loss(out["real_global_logit"], out["fake_global_logit"])
        g_local = AlignmentDiscriminators.ls_g_loss(out["gen_local_logit"])
        g_global = AlignmentDiscriminators.ls_g_loss(out["gen_global_logit"])
    else:
        zero = recon.new_zeros(())
        d_local = zero
        d_global = zero
        g_local = zero
        g_global = zero

    g_total = (
        weights["lambda_base"] * base_loss
        + weights["lambda_adv_local"] * g_local
        + weights["lambda_adv_global"] * g_global
    )
    d_total = d_local + d_global

    return {
        "g_total": g_total,
        "d_total": d_total,
        "base": base_loss,
        "recon": recon,
        "sg_obj": sg_obj,
        "sg_rel": sg_rel,
        "sg_sym": sg_sym,
        "bbox_l1": bbox_l1,
        "bbox_iou": bbox_iou,
        "disp": disp,
        "g_local": g_local,
        "g_global": g_global,
        "d_local": d_local,
        "d_global": d_global,
    }

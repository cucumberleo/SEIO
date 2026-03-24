import argparse
import os

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from seio.data.coco_stuff import COCOPseudoShadowOutpaintDataset, collate_fn
from seio.models import build_model
from seio.models.layout_to_image import rasterize_layout
from seio.utils import to_device


def masked_rank_metrics(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[float, float, float, int]:
    valid = mask.reshape(-1) > 0.5
    if int(valid.sum().item()) == 0:
        return 0.0, 0.0, 0.0, 0

    logits = logits.reshape(-1, logits.shape[-1])[valid]
    target = target.reshape(-1)[valid]
    target_scores = logits.gather(1, target.unsqueeze(1))
    ranks = (logits > target_scores).sum(dim=1) + 1

    return (
        float(ranks.float().sum().item()),
        float((ranks <= 1).float().sum().item()),
        float((ranks <= 3).float().sum().item()),
        int(ranks.numel()),
    )


def multilabel_miou(pred_map: torch.Tensor, gt_map: torch.Tensor, spatial_mask: torch.Tensor) -> tuple[float, int]:
    mask = spatial_mask.expand_as(pred_map) > 0.5
    pred_bool = pred_map > 0.5
    gt_bool = gt_map > 0.5

    pred_bool = pred_bool & mask
    gt_bool = gt_bool & mask

    inter = (pred_bool & gt_bool).sum(dim=(0, 2, 3)).float()
    union = (pred_bool | gt_bool).sum(dim=(0, 2, 3)).float()
    valid = union > 0
    if int(valid.sum().item()) == 0:
        return 0.0, 0
    return float((inter[valid] / union[valid].clamp(min=1.0)).sum().item()), int(valid.sum().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/coco_stuff.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=1024)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.dataset.root = os.path.abspath(cfg.dataset.root)
    if not os.path.isdir(cfg.dataset.root):
        raise SystemExit(f"Invalid dataset.root: {cfg.dataset.root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = COCOPseudoShadowOutpaintDataset(
        root=cfg.dataset.root,
        image_dir=cfg.val.image_dir,
        instances_json=cfg.val.instances_json,
        stuff_json=cfg.val.stuff_json,
        image_size=cfg.dataset.image_size,
        split="val",
        min_objects=cfg.dataset.min_objects,
        max_objects=cfg.dataset.max_objects,
        min_object_area=cfg.dataset.min_object_area,
        subset_ids_txt=cfg.val.get("subset_ids", ""),
        unobserved_ratio=cfg.dataset.unobserved_ratio,
        mask_mode=str(cfg.val.get("mask_mode", cfg.dataset.get("val_mask_mode", "right_half"))),
        use_stuff=cfg.dataset.use_stuff,
        max_visible=cfg.model.max_visible,
        max_hidden=cfg.model.max_hidden,
        shadow_source=cfg.shadow.source,
        shadow_mask_dir=cfg.shadow.mask_dir,
        shadow_mask_ext=cfg.shadow.mask_ext,
        shadow_detector_mask_dir=cfg.shadow.get("detector_mask_dir", ""),
        shadow_detector_mask_ext=cfg.shadow.get("detector_mask_ext", cfg.shadow.mask_ext),
        shadow_removed_image_dir=cfg.shadow.get("removed_image_dir", ""),
        shadow_removed_image_ext=cfg.shadow.get("removed_image_ext", ".png"),
        shadow_fallback_to_pseudo=cfg.shadow.fallback_to_pseudo,
        shadow_threshold=cfg.shadow.threshold,
    )

    model = build_model(cfg).to(device)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    model.eval()

    total = min(args.num_samples, len(ds))
    obj_rank_sum = obj_hit1_sum = obj_hit3_sum = 0.0
    rel_rank_sum = rel_hit1_sum = rel_hit3_sum = 0.0
    obj_count = rel_count = 0
    miou_sum = 0.0
    miou_count = 0

    with torch.no_grad():
        for idx in tqdm(range(total)):
            batch = collate_fn([ds[idx]])
            batch = to_device(batch, device)
            out = model(batch)

            obj_rank, obj_hit1, obj_hit3, cur_obj_count = masked_rank_metrics(
                out["pred_object_logits"],
                out["sg_object_target"],
                out["sg_object_mask"],
            )
            rel_rank, rel_hit1, rel_hit3, cur_rel_count = masked_rank_metrics(
                out["pred_relation_logits"],
                out["sg_relation_target"],
                out["sg_relation_mask"],
            )
            obj_rank_sum += obj_rank
            obj_hit1_sum += obj_hit1
            obj_hit3_sum += obj_hit3
            rel_rank_sum += rel_rank
            rel_hit1_sum += rel_hit1
            rel_hit3_sum += rel_hit3
            obj_count += cur_obj_count
            rel_count += cur_rel_count

            hidden_valid = batch["hidden_valid"]
            pred_hidden_cls = out["pred_object_logits"][:, batch["visible_boxes"].shape[1] :, :].argmax(dim=-1)
            pred_layout = rasterize_layout(
                out["pred_hidden_boxes"],
                pred_hidden_cls,
                hidden_valid,
                cfg.model.num_classes,
                cfg.dataset.image_size,
            )
            gt_layout = rasterize_layout(
                batch["hidden_boxes"],
                batch["hidden_cls"],
                hidden_valid,
                cfg.model.num_classes,
                cfg.dataset.image_size,
            )
            miou_value, miou_valid = multilabel_miou(pred_layout, gt_layout, batch["unobserved_mask"])
            miou_sum += miou_value
            miou_count += miou_valid

    print(
        {
            "object_ravg": obj_rank_sum / max(obj_count, 1),
            "object_hit_1": obj_hit1_sum / max(obj_count, 1),
            "object_hit_3": obj_hit3_sum / max(obj_count, 1),
            "relation_ravg": rel_rank_sum / max(rel_count, 1),
            "relation_hit_1": rel_hit1_sum / max(rel_count, 1),
            "relation_hit_3": rel_hit3_sum / max(rel_count, 1),
            "layout_miou": miou_sum / max(miou_count, 1),
        }
    )


if __name__ == "__main__":
    main()

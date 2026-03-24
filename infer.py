import argparse
import os

import torch
from omegaconf import OmegaConf
from torchvision.utils import save_image

from seio.data.coco_stuff import COCOPseudoShadowOutpaintDataset, collate_fn
from seio.models import build_model
from seio.utils import to_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/coco_stuff.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="./outputs/infer")
    parser.add_argument("--num_samples", type=int, default=16)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.dataset.root = os.path.abspath(cfg.dataset.root)
    if not os.path.isdir(cfg.dataset.root):
        raise SystemExit(f"Invalid dataset.root: {cfg.dataset.root}")

    os.makedirs(args.outdir, exist_ok=True)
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

    with torch.no_grad():
        for idx in range(min(args.num_samples, len(ds))):
            batch = collate_fn([ds[idx]])
            batch = to_device(batch, device)
            out = model(batch)

            pred = (out["pred_image"].clamp(-1, 1) + 1) / 2
            obs = (batch["observed_image"].clamp(-1, 1) + 1) / 2
            gt = (batch["full_image"].clamp(-1, 1) + 1) / 2
            grid = torch.cat([obs, pred, gt], dim=0)
            save_image(grid, os.path.join(args.outdir, f"sample_{idx:04d}.png"), nrow=3)


if __name__ == "__main__":
    main()

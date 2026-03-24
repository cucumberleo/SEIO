#!/usr/bin/env python3
"""Offline global shadow detection preprocessing with FDRNet.

This script is a thin wrapper around the official FDRNet model definition.
It loads the FDRNet checkpoint, runs sigmoid(logit) inference on every image
under an input directory, and writes 8-bit PNG masks to an output directory.

Expected use for SEIO:
- input_dir  -> seio/data/train2017 or seio/data/val2017
- output_dir -> seio/data/shadow_masks/istd/train2017 or .../val2017

Notes
-----
- The official FDRNet test script instantiates FDRNet with EfficientNet-B3,
  proj_planes=16, pred_planes=32, normalize=True, mu_init=0.4,
  reweight_mode='manual'. This wrapper follows the same setup.
- The official test pipeline applies no external normalization in the dataset;
  the model handles normalization internally when normalize=True.
- We save binary masks by default, with optional probability maps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline global shadow detection with FDRNet")
    p.add_argument("--repo", type=Path, required=True, help="Path to local FDRNet repo")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to FDRNet checkpoint, e.g. istd_epoch_010.pt")
    p.add_argument("--input_dir", type=Path, required=True, help="Directory of RGB images")
    p.add_argument("--output_dir", type=Path, required=True, help="Directory for output binary PNG masks")
    p.add_argument("--device", type=str, default="cuda", help="Torch device, e.g. cuda, cuda:0, cpu")
    p.add_argument("--threshold", type=float, default=0.5, help="Threshold for binary mask")
    p.add_argument("--recursive", action="store_true", help="Recurse through subdirectories")
    p.add_argument("--save_prob_dir", type=Path, default=None, help="Optional directory for probability PNGs")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    return p.parse_args()


def list_images(root: Path, recursive: bool) -> List[Path]:
    if recursive:
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def rel_png_path(src: Path, root: Path) -> Path:
    rel = src.relative_to(root)
    return rel.with_suffix(".png")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_model(repo: Path, ckpt_path: Path, device: torch.device):
    sys.path.insert(0, str(repo))
    from networks.fdrnet import FDRNet  # type: ignore

    model = FDRNet(
        backbone="efficientnet-b3",
        proj_planes=16,
        pred_planes=32,
        use_pretrained=True,
        fix_backbone=False,
        has_se=False,
        dropout_2d=0,
        normalize=True,
        mu_init=0.4,
        reweight_mode="manual",
    )

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] missing keys: {len(missing)}")
    if unexpected:
        print(f"[WARN] unexpected keys: {len(unexpected)}")

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_mask(model, image_path: Path, device: torch.device) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    x = to_tensor(img).unsqueeze(0).to(device)
    pred = torch.sigmoid(model(x)["logit"])[0, 0].detach().float().cpu().numpy()
    return pred


def save_uint8_png(arr: np.ndarray, out_path: Path) -> None:
    ensure_parent(out_path)
    Image.fromarray(arr).save(out_path)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    if not args.repo.exists():
        raise FileNotFoundError(f"FDRNet repo not found: {args.repo}")
    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_prob_dir is not None:
        args.save_prob_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.repo.resolve(), args.ckpt.resolve(), device)
    image_paths = list_images(args.input_dir.resolve(), args.recursive)
    if not image_paths:
        raise RuntimeError(f"No images found under: {args.input_dir}")

    print(f"[INFO] device     = {device}")
    print(f"[INFO] num_images = {len(image_paths)}")
    print(f"[INFO] input_dir  = {args.input_dir}")
    print(f"[INFO] output_dir = {args.output_dir}")

    for image_path in tqdm(image_paths, desc="FDRNet"):
        rel = rel_png_path(image_path, args.input_dir.resolve())
        out_mask = args.output_dir.resolve() / rel
        out_prob = None if args.save_prob_dir is None else args.save_prob_dir.resolve() / rel

        if (not args.overwrite) and out_mask.exists() and (out_prob is None or out_prob.exists()):
            continue

        prob = predict_mask(model, image_path, device)
        prob_u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
        mask_u8 = (prob >= float(args.threshold)).astype(np.uint8) * 255

        save_uint8_png(mask_u8, out_mask)
        if out_prob is not None:
            save_uint8_png(prob_u8, out_prob)

    print("[DONE] finished FDRNet preprocessing")


if __name__ == "__main__":
    main()

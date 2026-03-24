#!/usr/bin/env python3
"""Offline shadow-removal-style preprocessing with image-restoration-sde.

This script follows the official IR-SDE app/test flow:
1) build the model with create_model(opt)
2) build IRSDE(max_sigma, T, schedule, eps)
3) call sde.noise_state(LQ)
4) feed_data(noisy_state, LQ)
5) run model.test(sde, mode=sampling_mode)
6) save visuals['Output']

It is intended for offline preprocessing of full RGB images into restored images.
For SEIO, those outputs should be written under e.g.
  seio/data/shadow_removed/ir_sde/train2017
  seio/data/shadow_removed/ir_sde/val2017

Important
---------
The repository README says image-restoration-sde is generic and task-specific use
is controlled by the dataset/configuration. The provided deraining app/test code
is same-size restoration. If your checkpoint was not trained for same-size image
restoration, checkpoint loading or output behavior may not match. In particular,
`ir-sde-srx4.pth` looks like a super-resolution checkpoint by name, so verify that
it is really the shadow-removal model you intend to use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline image restoration preprocessing with IR-SDE")
    p.add_argument("--repo", type=Path, required=True, help="Path to local image-restoration-sde repo")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to pretrained model .pth")
    p.add_argument("--input_dir", type=Path, required=True, help="Directory of input RGB images")
    p.add_argument("--output_dir", type=Path, required=True, help="Directory of restored RGB images")
    p.add_argument("--device", type=str, default="cuda:0", help="Device, e.g. cuda:0 or cpu")
    p.add_argument("--recursive", action="store_true", help="Recurse through subdirectories")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    # SDE/test-time options, mirroring the official deraining test config.
    p.add_argument("--sampling_mode", type=str, default="posterior", choices=["posterior", "sde"])
    p.add_argument("--max_sigma", type=float, default=10.0)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--schedule", type=str, default="cosine")
    p.add_argument("--eps", type=float, default=0.005)

    # Generic restoration config. For same-size restoration, keep scale=1.
    p.add_argument("--distortion", type=str, default="derain")
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--which_model_G", type=str, default="ConditionalUNet")
    p.add_argument("--in_nc", type=int, default=3)
    p.add_argument("--out_nc", type=int, default=3)
    p.add_argument("--nf", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    return p.parse_args()


def list_images(root: Path, recursive: bool) -> List[Path]:
    if recursive:
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def rel_png_path(src: Path, root: Path) -> Path:
    return src.relative_to(root).with_suffix(".png")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def build_opt(args: argparse.Namespace) -> Dict:
    use_cuda = args.device != "cpu"
    gpu_ids = [int(args.device.split(":")[-1])] if use_cuda else None
    return {
        "name": "shadow-removal-offline",
        "suffix": None,
        "model": "denoising",
        "distortion": args.distortion,
        "gpu_ids": gpu_ids,
        "dist": False,
        "is_train": False,
        "sde": {
            "max_sigma": float(args.max_sigma),
            "T": int(args.T),
            "schedule": str(args.schedule),
            "eps": float(args.eps),
            "sampling_mode": str(args.sampling_mode),
        },
        "degradation": {
            "scale": int(args.scale),
            "sigma": 25,
            "noise_type": "G",
        },
        "network_G": {
            "which_model_G": str(args.which_model_G),
            "setting": {
                "in_nc": int(args.in_nc),
                "out_nc": int(args.out_nc),
                "nf": int(args.nf),
                "depth": int(args.depth),
                "upscale": int(args.scale),
            },
        },
        "path": {
            "pretrain_model_G": str(args.ckpt.resolve()),
            "strict_load": True,
        },
        "train": {},
    }


def import_irsde(repo: Path):
    sys.path.insert(0, str((repo / "codes").resolve()))
    sys.path.insert(0, str((repo / "codes/config/deraining").resolve()))

    import utils as util  # type: ignore
    from models import create_model  # type: ignore

    return util, create_model


def load_engine(repo: Path, args: argparse.Namespace):
    util, create_model = import_irsde(repo)
    opt = build_opt(args)
    model = create_model(opt)
    device = model.device
    sde = util.IRSDE(
        max_sigma=opt["sde"]["max_sigma"],
        T=opt["sde"]["T"],
        schedule=opt["sde"]["schedule"],
        eps=opt["sde"]["eps"],
        device=device,
    )
    sde.set_model(model.model)
    return util, model, sde


def read_lq_tensor(image_path: Path) -> torch.Tensor:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    rgb = bgr[:, :, [2, 1, 0]].astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous().float()
    return tensor


def main() -> None:
    args = parse_args()
    if not args.repo.exists():
        raise FileNotFoundError(f"IR-SDE repo not found: {args.repo}")
    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {args.input_dir}")

    util, model, sde = load_engine(args.repo.resolve(), args)
    image_paths = list_images(args.input_dir.resolve(), args.recursive)
    if not image_paths:
        raise RuntimeError(f"No images found under: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] repo       = {args.repo}")
    print(f"[INFO] ckpt       = {args.ckpt}")
    print(f"[INFO] input_dir  = {args.input_dir}")
    print(f"[INFO] output_dir = {args.output_dir}")
    print(f"[INFO] num_images = {len(image_paths)}")
    print(f"[INFO] device     = {model.device}")

    for image_path in tqdm(image_paths, desc="IR-SDE"):
        out_path = args.output_dir.resolve() / rel_png_path(image_path, args.input_dir.resolve())
        if out_path.exists() and not args.overwrite:
            continue

        lq = read_lq_tensor(image_path)
        noisy = sde.noise_state(lq)
        model.feed_data(noisy, lq)
        model.test(sde, mode=args.sampling_mode, save_states=False)
        visuals = model.get_current_visuals(need_GT=False)
        output = util.tensor2img(visuals["Output"].squeeze())

        ensure_parent(out_path)
        util.save_img(output, str(out_path))

    print("[DONE] finished IR-SDE preprocessing")


if __name__ == "__main__":
    main()

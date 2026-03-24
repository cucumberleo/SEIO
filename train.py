import argparse
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from seio.data.coco_stuff import COCOPseudoShadowOutpaintDataset, collate_fn
from seio.losses import build_losses
from seio.models import build_model
from seio.utils import get_rank, is_main_process, reduce_tensor, save_ckpt, seed_everything, to_device


def configure_runtime(cfg) -> None:
    if torch.cuda.is_available():
        allow_tf32 = bool(cfg.train.get("allow_tf32", True))
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = bool(cfg.train.get("cudnn_benchmark", True))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(str(cfg.train.get("matmul_precision", "high")))


def maybe_compile_module(module: torch.nn.Module, enabled: bool, mode: str):
    if not enabled or not hasattr(torch, "compile"):
        return module
    return torch.compile(module, mode=mode)


def maybe_compile_model(model: torch.nn.Module, cfg) -> torch.nn.Module:
    if not bool(cfg.train.get("compile", False)):
        return model

    compile_mode = str(cfg.train.get("compile_mode", "reduce-overhead"))
    compile_target = str(cfg.train.get("compile_target", "conv_blocks"))
    if compile_target == "full":
        return torch.compile(model, mode=compile_mode)

    if getattr(model, "shadow", None) is not None:
        model.shadow.shadow_removal = maybe_compile_module(model.shadow.shadow_removal, True, compile_mode)
        model.shadow.shadow_encoder = maybe_compile_module(model.shadow.shadow_encoder, True, compile_mode)
        model.shadow.illum_encoder = maybe_compile_module(model.shadow.illum_encoder, True, compile_mode)
    model.layout.visual_encoder = maybe_compile_module(model.layout.visual_encoder, True, compile_mode)
    model.generator.in_proj = maybe_compile_module(model.generator.in_proj, True, compile_mode)
    model.generator.encoder = maybe_compile_module(model.generator.encoder, True, compile_mode)
    model.generator.middle = maybe_compile_module(model.generator.middle, True, compile_mode)
    model.generator.out = maybe_compile_module(model.generator.out, True, compile_mode)
    if getattr(model, "discriminators", None) is not None:
        model.discriminators.local_d = maybe_compile_module(model.discriminators.local_d, True, compile_mode)
        model.discriminators.global_d = maybe_compile_module(model.discriminators.global_d, True, compile_mode)
    return model


def check_dataset_root(cfg) -> str:
    root = os.path.abspath(cfg.dataset.root)
    if not os.path.isdir(root):
        raise SystemExit(
            "Set dataset.root in configs/coco_stuff.yaml to a valid COCO-Stuff directory.\n"
            f"Current value: {cfg.dataset.root}"
        )

    required = [
        os.path.join(root, cfg.dataset.instances_json),
        os.path.join(root, cfg.dataset.stuff_json),
        os.path.join(root, cfg.dataset.image_dir),
    ]
    missing = [path for path in required if not os.path.exists(path)]
    if missing:
        raise SystemExit("Missing dataset files:\n" + "\n".join(missing))
    return root


def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        if not torch.cuda.is_available():
            raise SystemExit("Multi-GPU training requires CUDA. Launch this script with torchrun on GPU nodes.")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device.index)

    return distributed, rank, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def resolve_local_batch_size(global_batch_size: int, distributed: bool) -> int:
    grad_accum_steps = 1
    if not distributed:
        return global_batch_size // grad_accum_steps

    world_size = dist.get_world_size()
    total_shards = world_size * grad_accum_steps
    if global_batch_size < total_shards or global_batch_size % total_shards != 0:
        raise SystemExit(
            f"train.batch_size must be divisible by WORLD_SIZE for DDP. "
            f"Got batch_size={global_batch_size}, WORLD_SIZE={world_size}."
        )
    return global_batch_size // total_shards


def resolve_local_micro_batch_size(global_batch_size: int, distributed: bool, grad_accum_steps: int) -> int:
    if grad_accum_steps < 1:
        raise SystemExit(f"train.grad_accum_steps must be >= 1, got {grad_accum_steps}.")
    if not distributed:
        return global_batch_size // grad_accum_steps

    world_size = dist.get_world_size()
    total_shards = world_size * grad_accum_steps
    if global_batch_size < total_shards or global_batch_size % total_shards != 0:
        raise SystemExit(
            "train.batch_size must be divisible by WORLD_SIZE * grad_accum_steps for DDP. "
            f"Got batch_size={global_batch_size}, WORLD_SIZE={world_size}, grad_accum_steps={grad_accum_steps}."
        )
    return global_batch_size // total_shards


def build_dataloader(cfg, distributed: bool):
    grad_accum_steps = int(cfg.train.get("grad_accum_steps", 1))
    train_set = COCOPseudoShadowOutpaintDataset(
        root=cfg.dataset.root,
        image_dir=cfg.dataset.image_dir,
        instances_json=cfg.dataset.instances_json,
        stuff_json=cfg.dataset.stuff_json,
        image_size=cfg.dataset.image_size,
        split=str(cfg.dataset.get("split", "train")),
        min_objects=cfg.dataset.min_objects,
        max_objects=cfg.dataset.max_objects,
        min_object_area=cfg.dataset.min_object_area,
        subset_ids_txt=cfg.dataset.get("subset_ids", ""),
        unobserved_ratio=cfg.dataset.unobserved_ratio,
        mask_mode=str(cfg.dataset.get("mask_mode", "random_half")),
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
    sampler = (
        DistributedSampler(
            train_set,
            num_replicas=dist.get_world_size(),
            rank=get_rank(),
            shuffle=True,
            seed=cfg.seed,
            drop_last=True,
        )
        if distributed
        else None
    )
    num_workers = int(cfg.train.num_workers)
    pin_memory = bool(cfg.train.get("pin_memory", True))
    persistent_workers = bool(cfg.train.get("persistent_workers", num_workers > 0)) if num_workers > 0 else False
    prefetch_factor = int(cfg.train.get("prefetch_factor", 2))
    loader = DataLoader(
        train_set,
        batch_size=resolve_local_micro_batch_size(cfg.train.batch_size, distributed, grad_accum_steps),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    return loader, sampler


def split_parameter_groups(model):
    shadow_params = list(model.shadow.parameters()) if getattr(model, "shadow", None) is not None else []
    disc_params = list(model.discriminators.parameters()) if getattr(model, "discriminators", None) is not None else []

    shadow_ids = {id(p) for p in shadow_params}
    disc_ids = {id(p) for p in disc_params}
    main_params = [p for p in model.parameters() if id(p) not in shadow_ids and id(p) not in disc_ids]
    return shadow_params, main_params, disc_params


def build_log_postfix(losses, g_loss, d_loss):
    postfix = {
        "g": float(reduce_tensor(g_loss).item()),
        "base": float(reduce_tensor(losses["base"]).item()),
        "obj": float(reduce_tensor(losses["sg_obj"]).item()),
        "rel": float(reduce_tensor(losses["sg_rel"]).item()),
        "bbox": float(reduce_tensor(losses["bbox_iou"]).item()),
    }
    if d_loss is not None:
        postfix["d"] = float(reduce_tensor(d_loss).item())
    return postfix


def set_requires_grad(params, enabled: bool) -> None:
    for param in params:
        param.requires_grad_(enabled)


def should_sync_step(step: int, num_steps: int, grad_accum_steps: int) -> bool:
    return ((step + 1) % grad_accum_steps == 0) or (step + 1 == num_steps)


def maybe_no_sync(model: torch.nn.Module, distributed: bool, sync_now: bool):
    if distributed and not sync_now and hasattr(model, "no_sync"):
        return model.no_sync()
    return nullcontext()


def maybe_resume(model, opt_g, opt_d, scaler, resume_path: str | None) -> int:
    if not resume_path:
        return 0

    ckpt = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if ckpt.get("opt_g") is not None:
        opt_g.load_state_dict(ckpt["opt_g"])
    if opt_d is not None and ckpt.get("opt_d") is not None:
        opt_d.load_state_dict(ckpt["opt_d"])
    if ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt.get("epoch", 0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/coco_stuff.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    distributed, _, local_rank, device = setup_distributed()

    try:
        cfg = OmegaConf.load(args.config)
        cfg.dataset.root = check_dataset_root(cfg)
        configure_runtime(cfg)
        seed_everything(cfg.seed + get_rank())

        os.makedirs(cfg.output_dir, exist_ok=True)

        loader, sampler = build_dataloader(cfg, distributed)
        grad_accum_steps = int(cfg.train.get("grad_accum_steps", 1))
        if is_main_process():
            print(f"Filtered training samples: {len(loader.dataset)}")
        model = build_model(cfg).to(device)
        model = maybe_compile_model(model, cfg)
        shadow_params, main_params, disc_params = split_parameter_groups(model)

        param_groups = []
        if shadow_params:
            param_groups.append({"params": shadow_params, "lr": cfg.train.lr_shadow})
        if main_params:
            param_groups.append({"params": main_params, "lr": cfg.train.lr_main})
        opt_g = torch.optim.Adam(param_groups, weight_decay=cfg.train.wd)
        opt_d = torch.optim.Adam(disc_params, lr=cfg.train.lr_disc, weight_decay=cfg.train.wd) if disc_params else None

        scaler = GradScaler(enabled=bool(cfg.train.amp and device.type == "cuda"))
        loss_w = OmegaConf.to_container(cfg.loss, resolve=True)
        start_epoch = maybe_resume(model, opt_g, opt_d, scaler, args.resume)
        if distributed:
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )
            if is_main_process():
                print(
                    f"DDP enabled on {dist.get_world_size()} GPUs. "
                    f"Per-rank micro batch size: {resolve_local_micro_batch_size(cfg.train.batch_size, True, grad_accum_steps)}. "
                    f"Grad accum steps: {grad_accum_steps}. "
                    f"Global batch size: {cfg.train.batch_size}."
                )
                print(
                    f"Runtime opts: allow_tf32={bool(cfg.train.get('allow_tf32', True))}, "
                    f"cudnn_benchmark={bool(cfg.train.get('cudnn_benchmark', True))}, "
                    f"compile={bool(cfg.train.get('compile', False))}, "
                    f"compile_target={str(cfg.train.get('compile_target', 'conv_blocks'))}."
                )
                if start_epoch > 0:
                    print(f"Resuming from epoch {start_epoch}.")
        elif start_epoch > 0:
            print(f"Resuming from epoch {start_epoch}.")

        for epoch in range(start_epoch, cfg.train.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            model.train()
            pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{cfg.train.epochs}", disable=not is_main_process())
            for step, batch in enumerate(pbar):
                sync_now = should_sync_step(step, len(loader), grad_accum_steps)
                batch = to_device(batch, device)

                if step % grad_accum_steps == 0:
                    opt_g.zero_grad(set_to_none=True)
                    if opt_d is not None:
                        opt_d.zero_grad(set_to_none=True)

                if opt_d is not None:
                    set_requires_grad(shadow_params + main_params, False)
                    set_requires_grad(disc_params, True)
                    with maybe_no_sync(model, distributed, sync_now):
                        with autocast(enabled=scaler.is_enabled()):
                            out = model(batch)
                            losses = build_losses(batch, out, loss_w)
                            d_loss_raw = losses["d_total"]
                            d_loss = d_loss_raw / grad_accum_steps
                        scaler.scale(d_loss).backward()
                    if sync_now:
                        scaler.step(opt_d)
                    del out, losses
                else:
                    d_loss = None
                    d_loss_raw = None

                set_requires_grad(shadow_params + main_params, True)
                set_requires_grad(disc_params, False)
                with maybe_no_sync(model, distributed, sync_now):
                    with autocast(enabled=scaler.is_enabled()):
                        out = model(batch)
                        losses = build_losses(batch, out, loss_w)
                        g_loss_raw = losses["g_total"]
                        g_loss = g_loss_raw / grad_accum_steps
                    scaler.scale(g_loss).backward()

                if sync_now:
                    if cfg.train.grad_clip > 0:
                        scaler.unscale_(opt_g)
                        torch.nn.utils.clip_grad_norm_(shadow_params + main_params, cfg.train.grad_clip)
                    scaler.step(opt_g)
                    scaler.update()
                set_requires_grad(disc_params, True)

                if step % cfg.train.log_interval == 0:
                    postfix = build_log_postfix(losses, g_loss_raw, d_loss_raw)
                    if is_main_process():
                        pbar.set_postfix(**postfix)

            if (epoch + 1) % cfg.train.save_interval == 0 and is_main_process():
                save_ckpt(
                    os.path.join(cfg.output_dir, f"epoch_{epoch + 1}.pt"),
                    model,
                    opt_g,
                    opt_d,
                    epoch + 1,
                    scaler=scaler,
                )
            if distributed:
                dist.barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()

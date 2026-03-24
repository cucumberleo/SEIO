import os
import random

import numpy as np
import torch
import torch.distributed as dist


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def reduce_tensor(value: torch.Tensor, average: bool = True) -> torch.Tensor:
    if not is_dist_avail_and_initialized():
        return value.detach()

    reduced = value.detach().clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    if average:
        reduced /= get_world_size()
    return reduced


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def save_ckpt(
    path: str,
    model: torch.nn.Module,
    opt_g: torch.optim.Optimizer | None,
    opt_d: torch.optim.Optimizer | None,
    epoch: int,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": unwrap_model(model).state_dict(),
            "opt_g": None if opt_g is None else opt_g.state_dict(),
            "opt_d": None if opt_d is None else opt_d.state_dict(),
            "epoch": epoch,
            "scaler": None if scaler is None else scaler.state_dict(),
        },
        path,
    )

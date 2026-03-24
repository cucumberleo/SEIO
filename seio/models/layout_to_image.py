import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ResBlock


def align_tensor_to_module(tensor: torch.Tensor, module: nn.Module) -> torch.Tensor:
    ref_param = next(module.parameters())
    return tensor.to(device=ref_param.device, dtype=ref_param.dtype)


def sanitize_boxes(boxes: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(boxes, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)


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


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=timesteps.device, dtype=torch.float32) / max(half, 1)
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


def rasterize_layout(
    boxes: torch.Tensor,
    cls: torch.Tensor,
    valid: torch.Tensor,
    num_classes: int,
    size: int,
) -> torch.Tensor:
    boxes = sanitize_boxes(boxes)
    bsz, num_instances, _ = boxes.shape
    canvas = torch.zeros(bsz, num_classes + 1, size, size, device=boxes.device, dtype=boxes.dtype)
    for b in range(bsz):
        for i in range(num_instances):
            if valid[b, i] < 0.5:
                continue
            category = int(cls[b, i].item())
            x1, y1, x2, y2 = boxes[b, i]
            xx1 = int(torch.clamp(x1 * size, 0, size - 1).item())
            yy1 = int(torch.clamp(y1 * size, 0, size - 1).item())
            xx2 = max(xx1 + 1, int(torch.clamp(x2 * size, 1, size).item()))
            yy2 = max(yy1 + 1, int(torch.clamp(y2 * size, 1, size).item()))
            canvas[b, category, yy1:yy2, xx1:xx2] = 1.0
    return canvas


def rasterize_condition(boxes: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor, size: int) -> torch.Tensor:
    boxes = sanitize_boxes(boxes)
    bsz, _, channels = tokens.shape
    canvas = torch.zeros(bsz, channels, size, size, device=boxes.device, dtype=tokens.dtype)
    for b in range(bsz):
        for i in range(boxes.shape[1]):
            if valid[b, i] < 0.5:
                continue
            x1, y1, x2, y2 = boxes[b, i]
            xx1 = int(torch.clamp(x1 * size, 0, size - 1).item())
            yy1 = int(torch.clamp(y1 * size, 0, size - 1).item())
            xx2 = max(xx1 + 1, int(torch.clamp(x2 * size, 1, size).item()))
            yy2 = max(yy1 + 1, int(torch.clamp(y2 * size, 1, size).item()))
            canvas[b, :, yy1:yy2, xx1:xx2] += tokens[b, i].view(channels, 1, 1)
    return canvas


class LayoutToImageModule(nn.Module):
    """
    Conservative adapter:
    - keeps your current training interface
    - keeps rasterized layout conditioning
    - upgrades inference to a RePaint-style jump schedule

    This is NOT a verbatim port of official LayoutDiffusion.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        image_size: int = 256,
        use_shadow: bool = True,
        diffusion_steps: int = 1000,
        sample_steps: int = 25,
        beta_start: float = 1.0e-4,
        beta_end: float = 2.0e-2,
        repaint_use_resampling: bool = True,
        repaint_jump_length: int = 1,
        repaint_jump_n_sample: int = 4,
        repaint_start_resampling: int = 200,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.use_shadow = use_shadow
        self.num_timesteps = diffusion_steps
        self.sample_steps = sample_steps

        # RePaint-style inference controls
        self.repaint_use_resampling = repaint_use_resampling
        self.repaint_jump_length = repaint_jump_length
        self.repaint_jump_n_sample = repaint_jump_n_sample
        self.repaint_start_resampling = repaint_start_resampling

        self.layout_cond_dim = hidden_dim // 2
        self.layout_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.layout_cond_dim),
        )

        if use_shadow:
            self.shadow_cond_dim = hidden_dim // 2
            self.shadow_encoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.shadow_cond_dim),
            )
        else:
            self.shadow_cond_dim = 0
            self.shadow_encoder = None

        cond_ch = 3 + 1 + (num_classes + 1) + self.layout_cond_dim
        if use_shadow:
            cond_ch += 1 + self.shadow_cond_dim

        self.time_dim = hidden_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.time_to_encoder = nn.Linear(hidden_dim, hidden_dim)
        self.time_to_middle = nn.Linear(hidden_dim, hidden_dim)
        self.time_to_out = nn.Linear(hidden_dim, hidden_dim)

        # keep your current denoiser to stay checkpoint-compatible as much as possible
        self.in_proj = nn.Conv2d(3 + cond_ch, hidden_dim, 3, padding=1)
        self.encoder = nn.Sequential(ResBlock(hidden_dim), ResBlock(hidden_dim))
        self.middle = nn.Sequential(ResBlock(hidden_dim), ResBlock(hidden_dim), ResBlock(hidden_dim))
        self.out = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim // 2, 3, 3, padding=1),
        )

        self._logged_invalid_boxes = False

        betas = torch.linspace(beta_start, beta_end, diffusion_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

    def _extract(self, arr: torch.Tensor, timesteps: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        out = arr.gather(0, timesteps)
        return out.view(-1, 1, 1, 1).to(device=ref.device, dtype=ref.dtype)

    def _q_sample(self, x_start: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            self._extract(self.sqrt_alphas_cumprod, timesteps, x_start) * x_start
            + self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start) * noise
        )

    def _predict_start_from_noise(self, x_t: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            self._extract(self.sqrt_recip_alphas_cumprod, timesteps, x_t) * x_t
            - self._extract(self.sqrt_recipm1_alphas_cumprod, timesteps, x_t) * noise
        )

    def _denoise(self, noisy_image: torch.Tensor, condition_map: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        denoiser_input = torch.cat([noisy_image, condition_map], dim=1)
        h = self.in_proj(denoiser_input)

        time_input = timestep_embedding(timesteps, self.time_dim)
        time_input = align_tensor_to_module(time_input, self.time_mlp)
        time_hidden = self.time_mlp(time_input).to(device=h.device, dtype=h.dtype)

        h = h + self.time_to_encoder(time_hidden).unsqueeze(-1).unsqueeze(-1).to(dtype=h.dtype)
        h = self.encoder(h)
        h = h + self.time_to_middle(time_hidden).unsqueeze(-1).unsqueeze(-1).to(dtype=h.dtype)
        h = self.middle(h)
        h = h + self.time_to_out(time_hidden).unsqueeze(-1).unsqueeze(-1).to(dtype=h.dtype)
        return self.out(h)

    def _maybe_log_invalid_boxes(self, boxes: torch.Tensor, bbox_head_out: torch.Tensor) -> None:
        if self._logged_invalid_boxes or torch.isfinite(boxes).all():
            return

        self._logged_invalid_boxes = True
        print("[LayoutToImageModule] Invalid boxes detected before rasterization.")
        print(f"[LayoutToImageModule] bbox_head stats: {tensor_stats(bbox_head_out)}")
        invalid_entries = torch.nonzero(~torch.isfinite(boxes).all(dim=-1), as_tuple=False)
        for entry in invalid_entries[:8]:
            batch_idx, object_idx = entry.tolist()
            box_value = boxes[batch_idx, object_idx].detach().float().cpu().tolist()
            print(f"[LayoutToImageModule] sample={batch_idx} object={object_idx} box={box_value}")

    def _build_condition_maps(
        self,
        batch: Dict[str, torch.Tensor],
        sge_out: Dict[str, torch.Tensor],
        layout_out: Dict[str, torch.Tensor],
        shadow_out: Optional[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        ref_param = next(self.in_proj.parameters())

        visible_len = batch["visible_boxes"].shape[1]
        hidden_valid = batch["hidden_valid"].to(device=ref_param.device, dtype=ref_param.dtype)
        visible_valid = batch["visible_valid"].to(device=ref_param.device, dtype=ref_param.dtype)
        observed_mask = batch["observed_mask"].to(device=ref_param.device, dtype=ref_param.dtype)
        unobserved_mask = batch["unobserved_mask"].to(device=ref_param.device, dtype=ref_param.dtype)
        observed_image = batch["observed_image"].to(device=ref_param.device, dtype=ref_param.dtype)

        full_valid = torch.cat([visible_valid, hidden_valid], dim=1)
        full_boxes = layout_out["pred_full_boxes"].to(device=ref_param.device, dtype=ref_param.dtype)

        visible_cls = batch["visible_cls"].to(device=ref_param.device).long().clamp(min=0, max=self.num_classes)
        hidden_cls = sge_out["pred_object_logits"][:, visible_len:, :].argmax(dim=-1).clamp(max=self.num_classes)
        full_cls = torch.cat([visible_cls, hidden_cls], dim=1)

        self._maybe_log_invalid_boxes(full_boxes, layout_out["pred_boxes_all"])
        full_boxes = sanitize_boxes(full_boxes)

        layout_map = rasterize_layout(full_boxes, full_cls, full_valid, self.num_classes, self.image_size)

        layout_tokens = self.layout_encoder(
            align_tensor_to_module(layout_out["layout_node_features"][:, visible_len:, :], self.layout_encoder)
        )
        pred_hidden_boxes = sanitize_boxes(
            layout_out["pred_hidden_boxes"].to(device=ref_param.device, dtype=ref_param.dtype)
        )
        layout_cond_map = rasterize_condition(pred_hidden_boxes, layout_tokens, hidden_valid, self.image_size)

        condition_inputs = [observed_image, observed_mask, layout_map, layout_cond_map]

        if self.use_shadow:
            shadow_tokens = self.shadow_encoder(
                align_tensor_to_module(shadow_out["hidden_shadow_tokens"], self.shadow_encoder)
            )
            shadow_cond_map = rasterize_condition(pred_hidden_boxes, shadow_tokens, hidden_valid, self.image_size)
            shadow_mask = batch["shadow_mask"].to(device=ref_param.device, dtype=ref_param.dtype)
            condition_inputs.extend([shadow_mask, shadow_cond_map])
        else:
            shadow_cond_map = None

        condition_map = torch.cat(condition_inputs, dim=1)
        return {
            "observed_image": observed_image,
            "observed_mask": observed_mask,
            "unobserved_mask": unobserved_mask,
            "layout_map": layout_map,
            "layout_condition_map": layout_cond_map,
            "shadow_condition_map": shadow_cond_map,
            "condition_map": condition_map,
        }

    def _masked_diffusion_loss(
        self,
        pred_noise: torch.Tensor,
        target_noise: torch.Tensor,
        unobserved_mask: torch.Tensor,
    ) -> torch.Tensor:
        loss = (pred_noise - target_noise).pow(2)
        weight = unobserved_mask.expand_as(loss)
        denom = weight.sum().clamp(min=1.0)
        return (loss * weight).sum() / denom

    def _make_base_schedule(self) -> List[int]:
        times = torch.linspace(
            self.num_timesteps - 1,
            0,
            steps=self.sample_steps,
            device=self.betas.device,
            dtype=torch.float32,
        ).round().long().tolist()

        schedule: List[int] = []
        for t in times:
            t = int(t)
            if len(schedule) == 0 or schedule[-1] != t:
                schedule.append(t)
        if schedule[-1] != 0:
            schedule.append(0)
        return schedule

    def _make_repaint_schedule(self) -> List[int]:
        """
        RePaint-style jump schedule on top of a reduced base schedule.

        Example pattern:
        [999, 958, 916, 958, 916, 874, 916, 874, ...]
        """
        base = self._make_base_schedule()
        if (not self.repaint_use_resampling) or self.repaint_jump_n_sample <= 1:
            return base

        schedule: List[int] = [base[0]]
        for i in range(len(base) - 1):
            cur_t = base[i]
            next_t = base[i + 1]
            schedule.append(next_t)

            # only start jump-resampling after enough denoising
            if next_t > self.repaint_start_resampling:
                continue

            # jump to a noisier earlier time in the reduced schedule
            jump_idx = max(0, (i + 1) - self.repaint_jump_length)
            jump_t = base[jump_idx]

            if jump_t <= next_t:
                continue

            for _ in range(self.repaint_jump_n_sample - 1):
                schedule.append(jump_t)
                schedule.append(next_t)

        if schedule[-1] != 0:
            schedule.append(0)
        return schedule

    def _reverse_step(
        self,
        x_t: torch.Tensor,
        pred_x0: torch.Tensor,
        pred_noise: torch.Tensor,
        target_t: torch.Tensor,
    ) -> torch.Tensor:
        alpha_target = self._extract(self.alphas_cumprod, target_t, x_t)
        return torch.sqrt(alpha_target) * pred_x0 + torch.sqrt(torch.clamp(1.0 - alpha_target, min=0.0)) * pred_noise

    def _forward_jump(self, x: torch.Tensor, target_t: torch.Tensor) -> torch.Tensor:
        # conservative approximation of RePaint's "undo" step
        return self._q_sample(x.clamp(-1.0, 1.0), target_t, torch.randn_like(x))

    def _refresh_known_region(
        self,
        x: torch.Tensor,
        observed_image: torch.Tensor,
        observed_mask: torch.Tensor,
        unobserved_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        known = self._q_sample(observed_image, t, torch.randn_like(observed_image))
        return known * observed_mask + x * unobserved_mask

    def _sample_with_repaint(
        self,
        observed_image: torch.Tensor,
        observed_mask: torch.Tensor,
        unobserved_mask: torch.Tensor,
        condition_map: torch.Tensor,
    ) -> torch.Tensor:
        bsz = observed_image.shape[0]
        schedule = self._make_repaint_schedule()

        init_t = torch.full((bsz,), int(schedule[0]), device=observed_image.device, dtype=torch.long)
        x = torch.randn_like(observed_image)
        x = self._refresh_known_region(x, observed_image, observed_mask, unobserved_mask, init_t)

        for i in range(len(schedule) - 1):
            cur_t = int(schedule[i])
            next_t = int(schedule[i + 1])

            cur_ts = torch.full((bsz,), cur_t, device=observed_image.device, dtype=torch.long)
            next_ts = torch.full((bsz,), next_t, device=observed_image.device, dtype=torch.long)

            if next_t < cur_t:
                # reverse denoising step
                pred_noise = self._denoise(x, condition_map, cur_ts)
                pred_x0 = self._predict_start_from_noise(x, cur_ts, pred_noise).clamp(-1.0, 1.0)

                if next_t == 0:
                    x = pred_x0
                else:
                    x = self._reverse_step(x, pred_x0, pred_noise, next_ts)

                x = self._refresh_known_region(x, observed_image, observed_mask, unobserved_mask, next_ts)

            elif next_t > cur_t:
                # RePaint jump: re-noise and continue
                x = self._forward_jump(x, next_ts)
                x = self._refresh_known_region(x, observed_image, observed_mask, unobserved_mask, next_ts)

        return (observed_image * observed_mask + x * unobserved_mask).clamp(-1.0, 1.0)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        sge_out: Dict[str, torch.Tensor],
        layout_out: Dict[str, torch.Tensor],
        shadow_out: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        cond = self._build_condition_maps(batch, sge_out, layout_out, shadow_out)
        full_image = batch["full_image"].to(device=cond["observed_image"].device, dtype=cond["observed_image"].dtype)

        if self.training:
            bsz = full_image.shape[0]
            timestep = torch.randint(0, self.num_timesteps, (bsz,), device=full_image.device, dtype=torch.long)
            noise = torch.randn_like(full_image)
            noisy_image = self._q_sample(full_image, timestep, noise)

            known_noisy = self._q_sample(cond["observed_image"], timestep, torch.randn_like(cond["observed_image"]))
            noisy_image = known_noisy * cond["observed_mask"] + noisy_image * cond["unobserved_mask"]

            pred_noise = self._denoise(noisy_image, cond["condition_map"], timestep)
            pred_x0 = self._predict_start_from_noise(noisy_image, timestep, pred_noise).clamp(-1.0, 1.0)
            pred_image = pred_x0 * cond["unobserved_mask"] + cond["observed_image"] * cond["observed_mask"]
            diffusion_loss = self._masked_diffusion_loss(pred_noise, noise, cond["unobserved_mask"])

            disc_real_noise = torch.randn_like(full_image)
            disc_fake_noise = torch.randn_like(pred_image)
            disc_real_image = self._q_sample(full_image, timestep, disc_real_noise)
            disc_fake_image = self._q_sample(pred_image, timestep, disc_fake_noise)
        else:
            pred_noise = None
            timestep = None
            diffusion_loss = full_image.new_zeros(())
            pred_image = self._sample_with_repaint(
                cond["observed_image"],
                cond["observed_mask"],
                cond["unobserved_mask"],
                cond["condition_map"],
            )
            disc_real_image = None
            disc_fake_image = None

        out = {
            "pred_image": pred_image,
            "layout_map": cond["layout_map"],
            "layout_condition_map": cond["layout_condition_map"],
            "diffusion_loss": diffusion_loss,
        }
        if pred_noise is not None:
            out["pred_noise"] = pred_noise
            out["sampled_timestep"] = timestep
            out["disc_timestep"] = timestep
            out["disc_real_image"] = disc_real_image
            out["disc_fake_image"] = disc_fake_image
            out["disc_fake_image_detached"] = disc_fake_image.detach()
        if cond["shadow_condition_map"] is not None:
            out["shadow_condition_map"] = cond["shadow_condition_map"]
        return out
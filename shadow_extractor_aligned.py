from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvEncoder


def align_tensor_to_module(tensor: torch.Tensor, module: nn.Module) -> torch.Tensor:
    ref_param = next(module.parameters())
    return tensor.to(device=ref_param.device, dtype=ref_param.dtype)


class IlluminationEncoder(nn.Module):
    """Downsample the image-shadow pair to the W/16 x H/16 illumination cue in the paper."""

    def __init__(self, in_ch: int, dim: int):
        super().__init__()
        widths = [dim // 4, dim // 2, dim // 2, dim]
        layers = []
        c_in = in_ch
        for width in widths:
            layers.extend(
                [
                    nn.Conv2d(c_in, width, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(8, width),
                    nn.SiLU(),
                ]
            )
            c_in = width
        layers.append(ConvEncoder(dim, dim, depth=2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShadowExtractionModule(nn.Module):
    """
    Stage-1-aligned version:
    - requires global shadow detection mask M_s
    - requires visible-instance shadow mask M_s^v
    - requires pretrained shadow removal output Shadow_Removal(I)
    - removes the learned shadow-removal proxy fallback
    """

    def __init__(self, dim: int = 256, iters: int = 2, theta_merge: float = 0.6, theta_split: float = 0.08):
        super().__init__()
        self.iters = iters
        self.theta_merge = theta_merge
        self.theta_split = theta_split

        # Eq. (4): purified shadow feature encoder.
        self.shadow_encoder = ConvEncoder(3, dim, depth=8)
        self.illum_encoder = IlluminationEncoder(4, dim)

        self.connect_head = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )
        self.split_head = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    @staticmethod
    def _boxes_to_masks(boxes: torch.Tensor, valid: torch.Tensor, height: int, width: int) -> torch.Tensor:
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

    @staticmethod
    def _component_masks(mask: torch.Tensor, max_regions: int) -> Tuple[List[torch.Tensor], List[float]]:
        binary = (mask.detach().cpu().numpy() > 0.5).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(binary)
        components: List[Tuple[float, float, torch.Tensor]] = []
        h, w = binary.shape
        for label in range(1, num_labels):
            region = labels == label
            area = float(region.sum())
            if area <= 0:
                continue
            ys, xs = np.where(region)
            centroid_x = float(xs.mean()) / max(w, 1)
            centroid_y = float(ys.mean()) / max(h, 1)
            region_mask = torch.from_numpy(region.astype(np.float32))
            components.append((centroid_x + centroid_y * 1e-3, area / float(h * w), region_mask))
        components.sort(key=lambda item: item[0])
        selected = components[:max_regions]
        return [item[2] for item in selected], [item[1] for item in selected]

    @staticmethod
    def _masked_avg(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weight = mask.clamp(min=0.0, max=1.0)
        denom = weight.sum().clamp(min=1.0)
        return (feat * weight.unsqueeze(0)).sum(dim=(-2, -1)) / denom

    @staticmethod
    def _resize_mask(mask: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        return F.interpolate(mask[None, None], size=size, mode="nearest").squeeze(0).squeeze(0)

    def _tokenize_boxes(self, feat: torch.Tensor, boxes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        masks = self._boxes_to_masks(boxes, valid, feat.shape[-2], feat.shape[-1])
        tokens = []
        for b in range(feat.shape[0]):
            cur = []
            for i in range(masks.shape[1]):
                if valid[b, i] < 0.5:
                    cur.append(torch.zeros(feat.shape[1], device=feat.device, dtype=feat.dtype))
                    continue
                cur.append(self._masked_avg(feat[b], masks[b, i]))
            tokens.append(torch.stack(cur, dim=0))
        return torch.stack(tokens, dim=0)

    @staticmethod
    def _require_batch_key(batch: Dict[str, torch.Tensor], key: str) -> torch.Tensor:
        if key not in batch:
            raise KeyError(
                f"Stage 1 aligned mode requires batch['{key}']. "
                f"Please precompute and provide this field from the pretrained model."
            )
        return batch[key]

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ref_param = next(self.parameters())
        img = batch["observed_image"].to(device=ref_param.device, dtype=ref_param.dtype)

        # Paper-aligned required inputs.
        ms = self._require_batch_key(batch, "shadow_detector_mask").to(device=ref_param.device, dtype=ref_param.dtype)
        msv = self._require_batch_key(batch, "shadow_mask").to(device=ref_param.device, dtype=ref_param.dtype)
        removed = self._require_batch_key(batch, "shadow_removed_image").to(device=ref_param.device, dtype=ref_param.dtype)

        visible_boxes = batch["visible_boxes"].to(device=ref_param.device, dtype=ref_param.dtype)
        visible_valid = batch["visible_valid"].to(device=ref_param.device, dtype=ref_param.dtype)
        hidden_boxes = batch["hidden_boxes"].to(device=ref_param.device, dtype=ref_param.dtype)

        # Sanitize external inputs.
        ms = torch.nan_to_num(ms, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        msv = torch.nan_to_num(msv, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        removed = torch.nan_to_num(removed, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)

        # Eq. (3): I_s^p = M_s ⊙ (I - Shadow_Removal(I))
        i_ps = (ms * (img - removed)).clamp(-2.0, 2.0)

        # Eq. (4) + illumination cue.
        f_ps = torch.nan_to_num(self.shadow_encoder(i_ps), nan=0.0, posinf=0.0, neginf=0.0)
        illum_map = torch.nan_to_num(
            self.illum_encoder(torch.cat([img, ms], dim=1)),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        visible_shadow_tokens = self._tokenize_boxes(f_ps, visible_boxes, visible_valid)

        bsz, dim, height, width = f_ps.shape
        hidden_slots = hidden_boxes.shape[1]
        hidden_tokens = torch.zeros(bsz, hidden_slots, dim, device=img.device, dtype=f_ps.dtype)
        hidden_valid = torch.zeros(bsz, hidden_slots, device=img.device, dtype=f_ps.dtype)
        hidden_masks = torch.zeros(bsz, hidden_slots, height, width, device=img.device, dtype=f_ps.dtype)
        illum_tokens = torch.zeros(bsz, hidden_slots, dim, device=img.device, dtype=illum_map.dtype)

        # Paper-aligned rough hidden shadow area: M_s^u = M_s - M_s^v.
        rough_hidden_mask = ((ms > 0.5).float() * (1.0 - (msv > 0.5).float())).clamp(0.0, 1.0)

        for b in range(bsz):
            comp_masks, area_ratios = self._component_masks(rough_hidden_mask[b, 0], hidden_slots)

            tokens: List[torch.Tensor] = []
            il_tokens: List[torch.Tensor] = []
            masks: List[torch.Tensor] = []

            for comp_mask, area_ratio in zip(comp_masks, area_ratios):
                comp_mask = comp_mask.to(device=img.device, dtype=f_ps.dtype)
                pooled_feat = self._masked_avg(f_ps[b], comp_mask)
                pooled_illum = self._masked_avg(
                    illum_map[b],
                    self._resize_mask(comp_mask, illum_map.shape[-2:]),
                )
                tokens.append(pooled_feat)
                il_tokens.append(pooled_illum)
                masks.append(comp_mask)

                if area_ratio > self.theta_split and len(tokens) < hidden_slots:
                    split_input = align_tensor_to_module(torch.cat([pooled_feat, pooled_illum], dim=0), self.split_head)
                    delta = 0.1 * torch.tanh(self.split_head(split_input))
                    delta = delta.to(device=pooled_feat.device, dtype=pooled_feat.dtype)
                    tokens[-1] = pooled_feat + delta
                    tokens.append(pooled_feat - delta)
                    il_tokens.append(pooled_illum)
                    masks.append(comp_mask)

            if not tokens:
                continue

            token_tensor = torch.stack(tokens[:hidden_slots], dim=0)
            illum_tensor = torch.stack(il_tokens[:hidden_slots], dim=0)
            valid_tensor = torch.ones(token_tensor.shape[0], device=img.device, dtype=f_ps.dtype)

            for _ in range(self.iters):
                n = token_tensor.shape[0]
                if n <= 1:
                    break
                fi = token_tensor.unsqueeze(1).expand(n, n, dim)
                fj = token_tensor.unsqueeze(0).expand(n, n, dim)
                illum = illum_tensor.unsqueeze(1).expand(n, n, dim)
                connect_input = align_tensor_to_module(torch.cat([fi, fj, illum], dim=-1), self.connect_head)
                conn = torch.sigmoid(self.connect_head(connect_input)).squeeze(-1)
                conn = conn.to(device=token_tensor.device, dtype=token_tensor.dtype)
                conn = conn * (1.0 - torch.eye(n, device=token_tensor.device, dtype=token_tensor.dtype))
                merge_weight = (conn > self.theta_merge).float().to(device=token_tensor.device, dtype=token_tensor.dtype)
                denom = merge_weight.sum(dim=-1, keepdim=True).to(device=token_tensor.device, dtype=token_tensor.dtype) + 1.0
                merged = (merge_weight @ token_tensor) / denom
                token_tensor = 0.5 * token_tensor + 0.5 * merged

            hidden_tokens[b, : token_tensor.shape[0]] = token_tensor
            illum_tokens[b, : illum_tensor.shape[0]] = illum_tensor
            hidden_valid[b, : valid_tensor.shape[0]] = valid_tensor
            for idx, comp_mask in enumerate(masks[:hidden_slots]):
                hidden_masks[b, idx] = comp_mask

        return {
            "f_ps": f_ps,
            "illum_map": illum_map,
            "visible_shadow_tokens": visible_shadow_tokens,
            "hidden_shadow_tokens": hidden_tokens,
            "hidden_shadow_valid": hidden_valid,
            "hidden_shadow_masks": hidden_masks,
            "illum_tokens": illum_tokens,
        }

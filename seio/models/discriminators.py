from typing import Dict, Optional

import torch
import torch.nn as nn

from .blocks import PatchDiscriminator


class AlignmentDiscriminators(nn.Module):
    """Stage 3 alignment discriminators with diffusion timestep conditioning."""

    def __init__(self, num_timesteps: int = 1000):
        super().__init__()
        self.num_timesteps = max(int(num_timesteps), 1)
        self.local_d = PatchDiscriminator(in_ch=4)
        self.global_d = PatchDiscriminator(in_ch=4)

    @staticmethod
    def ls_d_loss(real_logit: torch.Tensor, fake_logit: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((real_logit - 1.0) ** 2).mean() + 0.5 * (fake_logit**2).mean()

    @staticmethod
    def ls_g_loss(fake_logit: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((fake_logit - 1.0) ** 2).mean()

    def _append_timestep(self, image: torch.Tensor, timestep: Optional[torch.Tensor]) -> torch.Tensor:
        if timestep is None:
            timestep_map = torch.zeros(image.shape[0], 1, image.shape[-2], image.shape[-1], device=image.device, dtype=image.dtype)
        else:
            timestep = timestep.to(device=image.device, dtype=image.dtype)
            norm = timestep / float(max(self.num_timesteps - 1, 1))
            timestep_map = norm.view(-1, 1, 1, 1).expand(-1, 1, image.shape[-2], image.shape[-1])
        return torch.cat([image, timestep_map], dim=1)

    def forward(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
        fake_detached: torch.Tensor,
        local_mask: torch.Tensor,
        global_mask: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ref_param = next(self.local_d.parameters())
        real = real.to(device=ref_param.device, dtype=ref_param.dtype)
        fake = fake.to(device=ref_param.device, dtype=ref_param.dtype)
        fake_detached = fake_detached.to(device=ref_param.device, dtype=ref_param.dtype)
        local_mask = local_mask.to(device=ref_param.device, dtype=ref_param.dtype)
        global_mask = global_mask.to(device=ref_param.device, dtype=ref_param.dtype)

        real_local = self._append_timestep(real * local_mask, timestep)
        fake_local_detached = self._append_timestep(fake_detached * local_mask, timestep)
        fake_local = self._append_timestep(fake * local_mask, timestep)
        real_global = self._append_timestep(real * global_mask, timestep)
        fake_global_detached = self._append_timestep(fake_detached * global_mask, timestep)
        fake_global = self._append_timestep(fake * global_mask, timestep)

        return {
            "real_local_logit": self.local_d(real_local),
            "fake_local_logit": self.local_d(fake_local_detached),
            "real_global_logit": self.global_d(real_global),
            "fake_global_logit": self.global_d(fake_global_detached),
            "gen_local_logit": self.local_d(fake_local),
            "gen_global_logit": self.global_d(fake_global),
        }

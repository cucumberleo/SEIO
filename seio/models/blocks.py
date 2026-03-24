import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.block(x) + x)


class ConvEncoder(nn.Module):
    def __init__(self, in_ch: int, dim: int, depth: int = 4):
        super().__init__()
        layers = [nn.Conv2d(in_ch, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.SiLU()]
        for _ in range(depth):
            layers.append(ResBlock(dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 64):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8]
        layers = []
        c_in = in_ch
        for c in chs:
            layers += [
                nn.Conv2d(c_in, c, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            c_in = c
        layers += [nn.Conv2d(c_in, 1, kernel_size=3, stride=1, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

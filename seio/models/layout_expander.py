from typing import Dict

import torch
import torch.nn as nn


class LayoutExpansionModule(nn.Module):
    """Stage 2 proxy for Eq. (17): combine visible layout features with encoded hidden shadow tokens."""

    def __init__(self, num_classes: int, hidden_dim: int = 256, nhead: int = 8, nlayers: int = 4):
        super().__init__()
        self.num_classes = num_classes

        self.cls_emb = nn.Embedding(num_classes + 1, hidden_dim)
        self.box_emb = nn.Linear(4, hidden_dim)
        self.visible_shadow_proj = nn.Linear(hidden_dim, hidden_dim)
        self.hidden_shadow_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, nlayers)

        self.cls_head = nn.Linear(hidden_dim, num_classes + 1)
        self.box_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid(),
        )

    def forward(self, batch: Dict[str, torch.Tensor], shadow_out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        v_cls = batch["visible_cls"].long().clamp(min=0, max=self.num_classes)
        v_box = batch["visible_boxes"].float()
        h_token = shadow_out["hidden_shadow_tokens"]
        h_illum = shadow_out["illum_tokens"]

        v_layout = self.cls_emb(v_cls) + self.box_emb(v_box)
        v_token = v_layout + self.visible_shadow_proj(shadow_out["visible_shadow_tokens"])
        h_cond = self.hidden_shadow_proj(torch.cat([h_token, h_illum], dim=-1))

        x = torch.cat([v_token, h_cond], dim=1)
        pad_mask = torch.cat(
            [
                batch["visible_valid"] < 0.5,
                shadow_out["hidden_shadow_valid"] < 0.5,
            ],
            dim=1,
        )
        z = self.encoder(x, src_key_padding_mask=pad_mask)

        h_len = h_token.shape[1]
        z_h = z[:, -h_len:, :]

        return {
            "pred_hidden_cls_logits": self.cls_head(z_h),
            "pred_hidden_boxes": self.box_head(z_h),
        }

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class LiquidState:
    state: torch.Tensor


class LiquidLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, state_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim)
        self.backbone = nn.Sequential(
            nn.Linear(in_dim + state_dim, state_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(state_dim * 2, state_dim),
            nn.SiLU(),
        )
        self.ff1 = nn.Linear(state_dim, state_dim)
        self.ff2 = nn.Linear(state_dim, state_dim)
        self.time_a = nn.Linear(state_dim, state_dim)
        self.time_b = nn.Linear(state_dim, state_dim)
        self.state_to_scale = nn.Sequential(nn.Linear(state_dim, out_dim), nn.Tanh())
        self.state_to_shift = nn.Linear(state_dim, out_dim)
        self.state_to_out = nn.Linear(state_dim, out_dim)
        self.state_dim = state_dim

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> LiquidState:
        return LiquidState(state=torch.zeros(batch_size, self.state_dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, liquid_state: LiquidState | None) -> tuple[torch.Tensor, LiquidState]:
        batch_size = x.size(0)
        pooled = x.mean(dim=1)
        if liquid_state is None:
            liquid_state = self.init_state(batch_size, x.device, x.dtype)
        h = self.backbone(torch.cat([pooled, liquid_state.state], dim=-1))
        ff1 = torch.tanh(self.ff1(h))
        ff2 = torch.tanh(self.ff2(h))
        interp = torch.sigmoid(-self.time_a(h) + self.time_b(h))
        next_state = ff1 * (1.0 - interp) + interp * ff2
        base_out = self.base(x)
        liquid_out = self.state_to_out(next_state).unsqueeze(1)
        scale = 1.0 + 0.25 * self.state_to_scale(next_state).unsqueeze(1)
        shift = self.state_to_shift(next_state).unsqueeze(1)
        out = (base_out + liquid_out) * scale + shift
        return out, LiquidState(state=next_state)

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .liquid_layers import LiquidLinear, LiquidState


class VisionLiquidSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("vision width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.q_proj = LiquidLinear(width, width, width, dropout)
        self.k_proj = LiquidLinear(width, width, width, dropout)
        self.v_proj = LiquidLinear(width, width, width, dropout)
        self.out_proj = LiquidLinear(width, width, width, dropout)
        self.dropout = nn.Dropout(dropout)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        return x.view(b, t, self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        states: dict[str, LiquidState] | None = None,
    ) -> tuple[torch.Tensor, dict[str, LiquidState]]:
        states = {} if states is None else states
        q, q_state = self.q_proj(x, states.get("q"))
        k, k_state = self.k_proj(x, states.get("k"))
        v, v_state = self.v_proj(x, states.get("v"))
        q = self._reshape(q)
        k = self._reshape(k)
        v = self._reshape(v)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v).transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.width)
        out, out_state = self.out_proj(context, states.get("out"))
        return out, {"q": q_state, "k": k_state, "v": v_state, "out": out_state}


class VisionLiquidFFN(nn.Module):
    def __init__(self, width: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = LiquidLinear(width, hidden_dim, width, dropout)
        self.fc2 = LiquidLinear(hidden_dim, width, width, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        states: dict[str, LiquidState] | None = None,
    ) -> tuple[torch.Tensor, dict[str, LiquidState]]:
        states = {} if states is None else states
        h, s1 = self.fc1(x, states.get("fc1"))
        h = F.gelu(h)
        h = self.dropout(h)
        y, s2 = self.fc2(h, states.get("fc2"))
        return y, {"fc1": s1, "fc2": s2}


class VisionDynamicBlock(nn.Module):
    def __init__(self, width: int, heads: int, refinement_steps: int, dropout: float) -> None:
        super().__init__()
        self.refinement_steps = refinement_steps
        self.attn = VisionLiquidSelfAttention(width, heads, dropout)
        self.ffn = VisionLiquidFFN(width, width * 4, dropout)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.gate = nn.Sequential(nn.Linear(width * 2, width), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = x
        attn_states: dict[str, LiquidState] | None = None
        ffn_states: dict[str, LiquidState] | None = None
        for _ in range(self.refinement_steps):
            attn_out, attn_states = self.attn(self.norm1(state), attn_states)
            state = state + self.gate(torch.cat([state, attn_out], dim=-1)) * attn_out
            ffn_out, ffn_states = self.ffn(self.norm2(state), ffn_states)
            state = state + self.gate(torch.cat([state, ffn_out], dim=-1)) * ffn_out
        return state


class VisionTransformerEncoder(nn.Module):
    """
    One-layer dynamic visual encoder:
    patch embedding + positional embedding + one dynamic visual block.
    """

    def __init__(
        self,
        image_size: int,
        patch_size: int,
        width: int,
        heads: int,
        refinement_steps: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.patch_embed = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.pos_emb = nn.Parameter(torch.zeros(1, num_patches, width))
        self.block = VisionDynamicBlock(width, heads, refinement_steps, dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(images)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_emb[:, : x.size(1), :]
        x = self.block(x)
        return self.norm(x)

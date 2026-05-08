from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .liquid_layers import LiquidLinear, LiquidState


class LiquidCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = LiquidLinear(d_model, d_model, d_model, dropout)
        self.k_proj = LiquidLinear(d_model, d_model, d_model, dropout)
        self.v_proj = LiquidLinear(d_model, d_model, d_model, dropout)
        self.out_proj = LiquidLinear(d_model, d_model, d_model, dropout)
        self.dropout = nn.Dropout(dropout)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        states: dict[str, LiquidState] = {}
        q, states["q"] = self.q_proj(x, states.get("q"))
        k, states["k"] = self.k_proj(x, states.get("k"))
        v, states["v"] = self.v_proj(x, states.get("v"))
        q = self._reshape(q)
        k = self._reshape(k)
        v = self._reshape(v)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        seq_len = x.size(1)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        if attention_mask is not None:
            key_mask = ~attention_mask[:, None, None, :]
            scores = scores.masked_fill(key_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v).transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model)
        out, _ = self.out_proj(context, states.get("out"))
        return out


class LiquidFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = LiquidLinear(d_model, hidden_dim, d_model, dropout)
        self.fc2 = LiquidLinear(hidden_dim, d_model, d_model, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, s1 = self.fc1(x, None)
        h = F.gelu(h)
        h = self.dropout(h)
        y, _ = self.fc2(h, None)
        _ = s1
        return y


class LiquidDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, hidden_dim: int, refinement_steps: int, dropout: float) -> None:
        super().__init__()
        self.refinement_steps = refinement_steps
        self.attn = LiquidCausalSelfAttention(d_model, num_heads, dropout)
        self.ffn = LiquidFFN(d_model, hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        state = x
        for _ in range(self.refinement_steps):
            a = self.attn(self.norm1(state), attention_mask)
            state = state + self.gate(torch.cat([state, a], dim=-1)) * a
            f = self.ffn(self.norm2(state))
            state = state + self.gate(torch.cat([state, f], dim=-1)) * f
        return state


class LiquidDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_blocks: int,
        refinement_steps: int,
        hidden_dim: int,
        max_seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [LiquidDecoderBlock(d_model, num_heads, hidden_dim, refinement_steps, dropout) for _ in range(num_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_emb(input_ids)

    def add_positions(self, embeddings: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(embeddings.size(1), device=embeddings.device)
        return embeddings + self.pos_emb(positions)[None, :, :]

    def forward_embeddings(self, embeddings: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.dropout(self.add_positions(embeddings))
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        x = self.final_norm(x)
        return self.lm_head(x)

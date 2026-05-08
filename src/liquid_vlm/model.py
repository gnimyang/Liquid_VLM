from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VLMConfig
from .decoder import LiquidDecoder
from .projector import VisualProjector
from .vision_encoder import VisionTransformerEncoder


class LiquidVisionLanguageModel(nn.Module):
    def __init__(self, config: VLMConfig, vocab_size: int) -> None:
        super().__init__()
        if config.num_blocks != 1:
            raise ValueError("This implementation fixes the decoder core to exactly one block.")
        self.config = config
        self.vision_encoder = VisionTransformerEncoder(
            image_size=config.image_size,
            patch_size=config.patch_size,
            width=config.vision_width,
            heads=config.vision_heads,
            refinement_steps=config.vision_refinement_steps,
            dropout=config.dropout,
        )
        self.projector = VisualProjector(
            in_dim=config.vision_width,
            out_dim=config.d_model,
            hidden_dim=config.projector_hidden,
            dropout=config.dropout,
        )
        self.decoder = LiquidDecoder(
            vocab_size=vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_blocks=config.num_blocks,
            refinement_steps=config.refinement_steps,
            hidden_dim=config.ffn_hidden,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        visual_tokens = self.projector(self.vision_encoder(images))
        text_embeddings = self.decoder.embed_text(input_ids)
        embeddings = torch.cat([visual_tokens, text_embeddings], dim=1)
        attention_mask = torch.ones(embeddings.size(0), embeddings.size(1), dtype=torch.bool, device=embeddings.device)
        logits = self.decoder.forward_embeddings(embeddings, attention_mask=attention_mask)
        text_logits = logits[:, visual_tokens.size(1) :, :]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(text_logits.reshape(-1, text_logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        return text_logits, loss

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        tokens = input_ids
        for _ in range(max_new_tokens):
            if tokens.size(1) >= self.config.max_text_len:
                break
            logits, _ = self(images, tokens)
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None and top_k > 0:
                values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits = next_logits.masked_fill(next_logits < values[:, [-1]], float("-inf"))
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens

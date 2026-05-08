from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class VLMConfig:
    seed: int = 42
    device: str = "auto"
    image_size: int = 64
    patch_size: int = 16
    vision_width: int = 128
    vision_heads: int = 4
    vision_refinement_steps: int = 3
    projector_hidden: int = 256
    d_model: int = 128
    num_heads: int = 4
    num_blocks: int = 1
    refinement_steps: int = 3
    ffn_hidden: int = 384
    dropout: float = 0.1
    max_text_len: int = 64
    max_seq_len: int = 128
    batch_size: int = 4
    eval_batch_size: int = 4
    max_steps: int = 300
    eval_interval: int = 50
    log_interval: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    warmup_steps: int = 20
    train_split: float = 0.9

    def to_dict(self) -> dict:
        return asdict(self)

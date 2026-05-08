from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from liquid_vlm.config import VLMConfig
from liquid_vlm.data import VLMSFTDataset, collate_batch, load_manifest, split_examples
from liquid_vlm.model import LiquidVisionLanguageModel
from liquid_vlm.processor import VLMProcessor
from liquid_vlm.tokenizer import SimpleTokenizer


def load_config(path: str) -> VLMConfig:
    return VLMConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, batch_size: int, shuffle: bool, pad_id: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_batch(b, pad_id=pad_id),
    )


def estimate_loss(model, loader, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            _, loss = model(images, input_ids, labels)
            losses.append(loss.item())
    model.train()
    return float(sum(losses) / max(len(losses), 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a liquid VLM on image-text supervision.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    device = choose_device(config.device)
    set_seed(config.seed)

    tokenizer = SimpleTokenizer.from_file(args.vocab)
    processor = VLMProcessor(config.image_size)
    examples = load_manifest(args.manifest)
    train_examples, val_examples = split_examples(examples, config.train_split, config.seed)
    train_ds = VLMSFTDataset(train_examples, tokenizer, processor, config.max_text_len)
    val_ds = VLMSFTDataset(val_examples, tokenizer, processor, config.max_text_len)
    train_loader = make_loader(train_ds, config.batch_size, True, tokenizer.pad_id)
    val_loader = make_loader(val_ds, config.eval_batch_size, False, tokenizer.pad_id)

    model = LiquidVisionLanguageModel(config, vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    def lr_for_step(step: int) -> float:
        if step < config.warmup_steps:
            return config.learning_rate * float(step + 1) / float(max(config.warmup_steps, 1))
        progress = (step - config.warmup_steps) / float(max(config.max_steps - config.warmup_steps, 1))
        return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    metrics_path = output_dir / "metrics.jsonl"

    best_val = float("inf")
    step = 0
    while step < config.max_steps:
        for batch in train_loader:
            lr = lr_for_step(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            _, loss = model(images, input_ids, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            if step % config.log_interval == 0:
                print(f"step={step} loss={loss.item():.4f} lr={lr:.6f}")

            if step % config.eval_interval == 0 or step == config.max_steps - 1:
                train_loss = estimate_loss(model, train_loader, device)
                val_loss = estimate_loss(model, val_loader, device)
                rec = {"step": step, "train_loss": train_loss, "val_loss": val_loss, "lr": lr}
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"eval step={step} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
                state = {"model_state": model.state_dict(), "config": config.to_dict(), "vocab_size": tokenizer.vocab_size}
                torch.save(state, ckpt_dir / "last.pt")
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save(state, ckpt_dir / "best.pt")

            step += 1
            if step >= config.max_steps:
                break


if __name__ == "__main__":
    main()

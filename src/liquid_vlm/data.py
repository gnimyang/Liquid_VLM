from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .processor import VLMProcessor
from .tokenizer import SimpleTokenizer


@dataclass
class Example:
    image_path: str
    text: str


def load_manifest(path: str) -> list[Example]:
    examples = []
    base_dir = Path(path).parent
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        image_path = str((base_dir / item["image"]).resolve()) if not Path(item["image"]).is_absolute() else item["image"]
        examples.append(Example(image_path=image_path, text=item["text"]))
    return examples


class VLMSFTDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        tokenizer: SimpleTokenizer,
        processor: VLMProcessor,
        max_text_len: int,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_text_len = max_text_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]
        image = self.processor.load_image(ex.image_path)
        text_ids = self.tokenizer.encode(ex.text, add_bos=False, add_eos=True)[: self.max_text_len]
        input_ids = [self.tokenizer.bos_id] + text_ids[:-1]
        labels = text_ids
        return {
            "image": image,
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def split_examples(examples: list[Example], train_split: float, seed: int) -> tuple[list[Example], list[Example]]:
    items = list(examples)
    random.Random(seed).shuffle(items)
    cutoff = max(1, int(len(items) * train_split))
    train_items = items[:cutoff]
    val_items = items[cutoff:] or items[: min(len(items), max(1, len(items) // 2))]
    return train_items, val_items


def collate_batch(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    images = torch.stack([x["image"] for x in batch], dim=0)
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        n = len(item["input_ids"])
        input_ids[i, :n] = item["input_ids"]
        labels[i, :n] = item["labels"]
    return {"images": images, "input_ids": input_ids, "labels": labels}

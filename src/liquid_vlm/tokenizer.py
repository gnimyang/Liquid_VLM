from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<image>"]


@dataclass
class Vocabulary:
    stoi: dict[str, int]
    itos: list[str]


class SimpleTokenizer:
    def __init__(self, vocab: Vocabulary, mode: str = "word") -> None:
        self.vocab = vocab
        self.mode = mode
        self.pad_id = vocab.stoi["<pad>"]
        self.bos_id = vocab.stoi["<bos>"]
        self.eos_id = vocab.stoi["<eos>"]
        self.unk_id = vocab.stoi["<unk>"]
        self.image_id = vocab.stoi["<image>"]

    @staticmethod
    def split_text(text: str, mode: str) -> list[str]:
        if mode == "char":
            return list(text)
        if mode == "word":
            return TOKEN_PATTERN.findall(text)
        raise ValueError(f"Unsupported tokenizer mode: {mode}")

    @classmethod
    def build_from_texts(cls, texts: list[str], mode: str = "word", min_freq: int = 1) -> "SimpleTokenizer":
        counts = Counter()
        for text in texts:
            counts.update(cls.split_text(text, mode))
        vocab_tokens = list(SPECIAL_TOKENS)
        vocab_tokens.extend(sorted(token for token, freq in counts.items() if freq >= min_freq))
        stoi = {token: idx for idx, token in enumerate(vocab_tokens)}
        return cls(Vocabulary(stoi=stoi, itos=vocab_tokens), mode=mode)

    @classmethod
    def from_file(cls, path: str | Path) -> "SimpleTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(Vocabulary(stoi=payload["stoi"], itos=payload["itos"]), mode=payload["mode"])

    def save(self, path: str | Path) -> None:
        payload = {"mode": self.mode, "stoi": self.vocab.stoi, "itos": self.vocab.itos}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = True) -> list[int]:
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for token in self.split_text(text, self.mode):
            ids.append(self.vocab.stoi.get(token, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        tokens = []
        for idx in ids:
            token = self.vocab.itos[idx]
            if skip_special and token in SPECIAL_TOKENS:
                continue
            tokens.append(token)
        if self.mode == "char":
            return "".join(tokens)
        text = " ".join(tokens)
        return re.sub(r"\s+([,.!?;:])", r"\1", text)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab.itos)

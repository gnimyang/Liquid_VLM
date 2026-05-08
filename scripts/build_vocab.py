from __future__ import annotations

import argparse

from liquid_vlm.data import load_manifest
from liquid_vlm.tokenizer import SimpleTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a vocabulary from a VLM JSONL manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", choices=["char", "word"], default="word")
    parser.add_argument("--min_freq", type=int, default=1)
    args = parser.parse_args()
    examples = load_manifest(args.manifest)
    tokenizer = SimpleTokenizer.build_from_texts([ex.text for ex in examples], mode=args.tokenizer, min_freq=args.min_freq)
    tokenizer.save(args.output)
    print(f"Saved vocab to {args.output}")
    print(f"Vocab size: {tokenizer.vocab_size}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import torch

from liquid_vlm.config import VLMConfig
from liquid_vlm.model import LiquidVisionLanguageModel
from liquid_vlm.processor import VLMProcessor
from liquid_vlm.tokenizer import SimpleTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the liquid VLM.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="describe:")
    parser.add_argument("--max_new_tokens", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    tokenizer = SimpleTokenizer.from_file(args.vocab)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = VLMConfig(**checkpoint["config"])
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    model = LiquidVisionLanguageModel(cfg, vocab_size=checkpoint["vocab_size"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    processor = VLMProcessor(cfg.image_size)
    image = processor.load_image(args.image).unsqueeze(0).to(device)
    prompt_ids = [tokenizer.bos_id] + tokenizer.encode(args.prompt, add_bos=False, add_eos=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(image, input_ids, args.max_new_tokens, args.temperature, args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()

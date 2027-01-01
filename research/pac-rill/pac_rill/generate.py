from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .codec import BOS_ID, ByteCodec
from .model import PACRillConfig, PACRillLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate with a trained PAC-Rill checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-bytes", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.max_new_bytes < 1 or args.temperature <= 0 or args.top_k < 1:
        raise ValueError("max-new-bytes, temperature and top-k must be positive")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("format") != "pac-rill-v1":
        raise ValueError("Unsupported checkpoint format")
    config = PACRillConfig(**checkpoint["config"])
    model = PACRillLM(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    prompt_ids = ByteCodec.encode(args.prompt, add_bos=True)
    if not prompt_ids:
        prompt_ids = [BOS_ID]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []

    with torch.no_grad():
        logits, state = model(input_ids)
        next_logits = logits[:, -1, :]
        for _ in range(args.max_new_bytes):
            scores = next_logits[0] / args.temperature
            if args.top_k < scores.numel():
                cutoff = torch.topk(scores, args.top_k).values[-1]
                scores = scores.masked_fill(scores < cutoff, float("-inf"))
            next_id = int(
                torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1).item()
            )
            if next_id == BOS_ID:
                break
            generated.append(next_id)
            token = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, state = model(token, state)
            next_logits = logits[:, -1, :]

    print(ByteCodec.decode(generated))


if __name__ == "__main__":
    main()

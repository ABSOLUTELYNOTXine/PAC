from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .codec import ByteCodec, EOS_ID
from .model import PACRillConfig, PACRillLM
from .utf8 import allowed_next_bytes, has_pending_bytes, new_utf8_decoder


def load_model_checkpoint(path: Path, device: torch.device) -> PACRillLM:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "pac-rill-model-v2":
        raise ValueError("Unsupported checkpoint; expected pac-rill-model-v2")
    config = PACRillConfig(**checkpoint["config"])
    model = PACRillLM(config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model


def generate_bytes(
    model: PACRillLM,
    prompt: str,
    max_new_bytes: int = 160,
    temperature: float = 0.8,
    top_k: int = 24,
    seed: int = 17,
) -> bytes:
    if max_new_bytes < 1:
        raise ValueError("max_new_bytes must be positive")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    device = model.byte.weight.device
    prompt_ids = torch.tensor(
        [ByteCodec.encode_chat_prompt(prompt)],
        dtype=torch.long,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    decoder = new_utf8_decoder()
    generated: list[int] = []

    with torch.inference_mode():
        logits, state = model(prompt_ids)
        next_logits = logits[:, -1, :]
        for _ in range(max_new_bytes):
            allowed = allowed_next_bytes(decoder)
            candidate_ids = list(allowed)
            if not has_pending_bytes(decoder):
                candidate_ids.append(EOS_ID)
            candidates = torch.tensor(candidate_ids, dtype=torch.long, device=device)
            scores = next_logits[0].index_select(0, candidates)

            if temperature > 0:
                scores = scores / temperature
            if top_k < scores.numel():
                keep = torch.topk(scores, top_k).indices
                scores = scores.index_select(0, keep)
                candidates = candidates.index_select(0, keep)

            if temperature == 0:
                selected_index = int(torch.argmax(scores).item())
            else:
                probabilities = torch.softmax(scores, dim=-1)
                if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
                    raise FloatingPointError("Generation produced invalid sampling probabilities")
                selected_index = int(
                    torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=generator,
                    ).item()
                )
            token_id = int(candidates[selected_index].item())

            if token_id == EOS_ID:
                break
            decoder.decode(bytes((token_id,)), final=False)
            generated.append(token_id)
            token = torch.tensor([token_id], dtype=torch.long, device=device)
            next_logits, state, _ = model.step(token, state)
    if has_pending_bytes(decoder):
        pending_count = len(decoder.getstate()[0])
        if pending_count:
            generated = generated[:-pending_count]
    return bytes(generated)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a UTF-8-safe PAC-Rill assistant response"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-bytes", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model = load_model_checkpoint(args.checkpoint, device)
    result = generate_bytes(
        model,
        args.prompt,
        max_new_bytes=args.max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(result.decode("utf-8", errors="strict"))


if __name__ == "__main__":
    main()

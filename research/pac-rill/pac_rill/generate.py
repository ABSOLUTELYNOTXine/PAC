from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .codec import (
    ASSISTANT_ID,
    BOS_ID,
    END_MESSAGE_ID,
    EOS_ID,
    USER_ID,
    ByteCodec,
)
from .model import PACRillConfig, PACRillLM, RillState
from .utf8 import allowed_pac_bytes, has_pending_bytes, new_utf8_decoder
from .text_policy import validate_pac_ascii


MAX_PROMPT_TOKENS = 2048
MAX_NEW_BYTES_LIMIT = 512


@dataclass(frozen=True)
class GenerationResult:
    output: bytes
    state: RillState
    stop_token: int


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


def generate_reply(
    model: PACRillLM,
    prompt_tokens: list[int],
    state: RillState | None = None,
    max_new_bytes: int = 160,
    temperature: float = 0.8,
    top_k: int = 24,
    seed: int = 17,
) -> GenerationResult:
    if not isinstance(max_new_bytes, int) or isinstance(max_new_bytes, bool):
        raise TypeError("max_new_bytes must be an integer")
    if not 1 <= max_new_bytes <= MAX_NEW_BYTES_LIMIT:
        raise ValueError(f"max_new_bytes must be between 1 and {MAX_NEW_BYTES_LIMIT}")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    if not prompt_tokens:
        raise ValueError("prompt_tokens cannot be empty")
    if len(prompt_tokens) > MAX_PROMPT_TOKENS:
        raise ValueError(f"prompt exceeds the {MAX_PROMPT_TOKENS}-token context budget")
    if any(not isinstance(token, int) or isinstance(token, bool) for token in prompt_tokens):
        raise TypeError("prompt tokens must be integers")
    if any(token < 0 or token >= model.config.vocab_size for token in prompt_tokens):
        raise ValueError("prompt contains a token outside the model vocabulary")
    if any(128 <= token <= 255 for token in prompt_tokens):
        raise ValueError("PAC prompts must use ASCII English byte content")
    if any(token < 32 and token not in (9, 10, 13) for token in prompt_tokens if token < 128):
        raise ValueError("PAC prompts contain disallowed ASCII control bytes")

    device = model.byte.weight.device
    recurrent_state = state if state is not None else model.initial_state(1, device=device)
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    decoder = new_utf8_decoder()
    generated: list[int] = []
    stop_token: int | None = None

    with torch.inference_mode():
        logits, recurrent_state = model(input_ids, recurrent_state)
        next_logits = logits[:, -1, :]

        while len(generated) < max_new_bytes or has_pending_bytes(decoder):
            candidate_ids = allowed_pac_bytes(decoder)
            has_visible_content = any(value not in (9, 10, 13, 32) for value in generated)
            if not has_pending_bytes(decoder) and has_visible_content:
                candidate_ids.extend((END_MESSAGE_ID, EOS_ID))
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
                if (
                    not torch.isfinite(probabilities).all()
                    or float(probabilities.sum().item()) <= 0.0
                ):
                    raise FloatingPointError(
                        "Generation produced invalid sampling probabilities"
                    )
                selected_index = int(
                    torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=generator,
                    ).item()
                )

            token_id = int(candidates[selected_index].item())
            if token_id in (END_MESSAGE_ID, EOS_ID):
                stop_token = token_id
                _, recurrent_state, _ = model.step(
                    torch.tensor([token_id], dtype=torch.long, device=device),
                    recurrent_state,
                )
                break

            decoder.decode(bytes((token_id,)), final=False)
            generated.append(token_id)
            next_logits, recurrent_state, _ = model.step(
                torch.tensor([token_id], dtype=torch.long, device=device),
                recurrent_state,
            )

        if has_pending_bytes(decoder):
            pending_count = len(decoder.getstate()[0])
            if pending_count:
                generated = generated[:-pending_count]

        if stop_token is None:
            stop_token = END_MESSAGE_ID
            _, recurrent_state, _ = model.step(
                torch.tensor([END_MESSAGE_ID], dtype=torch.long, device=device),
                recurrent_state,
            )

    if stop_token not in (END_MESSAGE_ID, EOS_ID):
        raise RuntimeError("Generation ended without a valid message boundary")
    if not any(value not in (9, 10, 13, 32) for value in generated):
        raise RuntimeError("PAC-Rill produced no visible speech content; the cognitive core must handle silence")
    return GenerationResult(bytes(generated), recurrent_state, stop_token)


def generate_bytes(
    model: PACRillLM,
    prompt: str,
    max_new_bytes: int = 160,
    temperature: float = 0.8,
    top_k: int = 24,
    seed: int = 17,
) -> bytes:
    validate_pac_ascii(prompt, "prompt")
    result = generate_reply(
        model,
        ByteCodec.encode_chat_prompt(prompt),
        max_new_bytes=max_new_bytes,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
    )
    return result.output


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

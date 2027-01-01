from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .chat import CHAT_SYSTEM_PROMPT
from .codec import ASSISTANT_ID, END_MESSAGE_ID, ByteCodec
from .generate import load_model_checkpoint
from .model import PACRillLM


def _history(
    first_user: str,
    first_reply: str,
    second_user: str,
    second_reply: str,
    question: str,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        {"role": "user", "content": first_user},
        {"role": "assistant", "content": first_reply},
        {"role": "user", "content": second_user},
        {"role": "assistant", "content": second_reply},
        {"role": "user", "content": question},
    ]


DIALOGUE_PAIRS = (
    {
        "name": "name retention",
        "left": _history(
            "My name is Alex.",
            "I will use Alex as your name.",
            "We can talk about another topic for a moment.",
            "Understood. We can return to your name later.",
            "What is my name?",
        ),
        "right": _history(
            "My name is Morgan.",
            "I will use Morgan as your name.",
            "We can talk about another topic for a moment.",
            "Understood. We can return to your name later.",
            "What is my name?",
        ),
        "left_reply": "Your name is Alex.",
        "right_reply": "Your name is Morgan.",
    },
    {
        "name": "corrected material",
        "left": _history(
            "I first reported iron, but I checked again and it was copper.",
            "The corrected material is copper.",
            "Let's leave that detail aside for a moment.",
            "All right. We can return to the corrected result.",
            "Which material was actually found?",
        ),
        "right": _history(
            "I first reported copper, but I checked again and it was iron.",
            "The corrected material is iron.",
            "Let's leave that detail aside for a moment.",
            "All right. We can return to the corrected result.",
            "Which material was actually found?",
        ),
        "left_reply": "The corrected material was copper.",
        "right_reply": "The corrected material was iron.",
    },
    {
        "name": "current creature name",
        "left": _history(
            "The creature was originally called Bristle.",
            "I will refer to it as Bristle for now.",
            "I changed its name to Sedge.",
            "The current name is Sedge. Bristle was the earlier name.",
            "What is the creature's current name?",
        ),
        "right": _history(
            "The creature was originally called Sedge.",
            "I will refer to it as Sedge for now.",
            "I changed its name to Bristle.",
            "The current name is Bristle. Sedge was the earlier name.",
            "What is the creature's current name?",
        ),
        "left_reply": "The creature's current name is Sedge.",
        "right_reply": "The creature's current name is Bristle.",
    },
    {
        "name": "corrected route",
        "left": _history(
            "The path initially looked like it went north.",
            "You first thought the path went north.",
            "I checked the map and it actually goes east.",
            "The corrected direction is east, not north.",
            "Which direction should we use?",
        ),
        "right": _history(
            "The path initially looked like it went east.",
            "You first thought the path went east.",
            "I checked the map and it actually goes north.",
            "The corrected direction is north, not east.",
            "Which direction should we use?",
        ),
        "left_reply": "We should use the east direction.",
        "right_reply": "We should use the north direction.",
    },
    {
        "name": "priority tracking",
        "left": _history(
            "My two tasks are fixing jaw clipping and adding sound effects.",
            "You have two tasks: jaw clipping and sound effects.",
            "Fixing the jaw is more important right now.",
            "Then jaw clipping is the current priority.",
            "What should I work on first?",
        ),
        "right": _history(
            "My two tasks are fixing jaw clipping and adding sound effects.",
            "You have two tasks: jaw clipping and sound effects.",
            "Adding sound effects is more important right now.",
            "Then sound effects are the current priority.",
            "What should I work on first?",
        ),
        "left_reply": "Work on the jaw clipping first.",
        "right_reply": "Work on the sound effects first.",
    },
)


def score_reply(model: PACRillLM, messages: list[dict[str, str]], reply: str) -> float:
    prompt = ByteCodec.encode_messages(messages, add_bos=True, add_eos=False)
    prompt.append(ASSISTANT_ID)
    target = [*ByteCodec.encode(reply), END_MESSAGE_ID]
    input_tokens = prompt + target[:-1]
    device = model.byte.weight.device
    input_ids = torch.tensor([input_tokens], dtype=torch.long, device=device)
    target_ids = torch.tensor([target], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits, _ = model(input_ids)
        start = len(prompt) - 1
        selected = logits[:, start:start + len(target), :]
        loss = F.cross_entropy(
            selected.reshape(-1, selected.shape[-1]),
            target_ids.reshape(-1),
            reduction="mean",
        )
    return float(loss.item())


def evaluate_dialogue_context(model: PACRillLM) -> dict[str, object]:
    results: list[dict[str, float | str | bool]] = []
    for pair in DIALOGUE_PAIRS:
        left_match = score_reply(model, pair["left"], pair["left_reply"])
        left_cross = score_reply(model, pair["right"], pair["left_reply"])
        right_match = score_reply(model, pair["right"], pair["right_reply"])
        right_cross = score_reply(model, pair["left"], pair["right_reply"])
        margin = ((left_cross - left_match) + (right_cross - right_match)) / 2.0
        results.append(
            {
                "name": str(pair["name"]),
                "left_match_loss": left_match,
                "left_cross_loss": left_cross,
                "right_match_loss": right_match,
                "right_cross_loss": right_cross,
                "context_margin": margin,
                "passed": margin > 0.0,
            }
        )

    margins = [float(item["context_margin"]) for item in results]
    positive_fraction = sum(margin > 0.0 for margin in margins) / len(margins)
    return {
        "format": "pac-rill-dialogue-context-eval-v1",
        "parameter_count": model.parameter_count,
        "pair_count": len(results),
        "mean_context_margin": mean(margins),
        "positive_pair_fraction": positive_fraction,
        "passed": mean(margins) > 0.0 and positive_fraction >= 0.6,
        "probes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure whether PAC-Rill uses earlier dialogue context"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but CUDA is unavailable")

    model = load_model_checkpoint(args.checkpoint, device)
    result = evaluate_dialogue_context(model)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + chr(10), encoding="utf-8")
    if not bool(result["passed"]):
        raise SystemExit(
            "PAC-Rill failed the dialogue-context benchmark. "
            "It is not ready for conversational approval."
        )


if __name__ == "__main__":
    main()

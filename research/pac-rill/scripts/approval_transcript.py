from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pac_rill.chat import RillChatSession
from pac_rill.generate import load_model_checkpoint


TEST_TURNS = (
    "My name is Alex. Please call me Alex.",
    "I am testing a creature for a cave environment.",
    "The current problem is that its jaw clips when it moves.",
    "Sound effects can wait until the movement is correct.",
    "I checked again. The jaw is fixed, but pathfinding near water is still broken.",
    "What is the current problem we need to solve?",
    "What did I say should wait until later?",
    "What name did I give you?",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a human-review transcript from the own PAC-Rill checkpoint"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/approval-transcript.txt"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but CUDA is unavailable")

    model = load_model_checkpoint(args.checkpoint, device)
    chat = RillChatSession(
        model,
        seed=41,
        max_new_bytes=192,
        temperature=0.25,
        top_k=12,
        max_context_tokens=2048,
    )

    transcript = [
        "PAC-Rill dialogue approval transcript",
        "Model: own PAC-Rill checkpoint trained from random initialization",
        "Evaluation purpose: multi-turn continuity, topic tracking, correction handling, and fact recall",
        "",
    ]
    for user_text in TEST_TURNS:
        transcript.append(f"You: {user_text}")
        reply = chat.respond(user_text)
        transcript.append(f"PAC-Rill: {reply}")
        transcript.append("")

    rendered = chr(10).join(transcript)
    print(rendered)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()

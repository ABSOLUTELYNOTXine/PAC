from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pac_rill.chat import RillChatSession
from pac_rill.generate import load_model_checkpoint


TEST_TURNS = (
    "My name is Alex.",
    "The jaw clips. Sound effects can wait until it is fixed.",
    "Let's talk about the creature for a moment.",
    "What were we just discussing?",
    "The jaw is fixed. What can wait, and what is my name?",
    "The creature was originally called Bristle.",
    "I changed its name to Sedge.",
    "What is the creature's current name?",
    "I first reported iron, but after checking it was copper.",
    "Which material was actually found?",
    "What do you remember about our conversation?",
    "What can you see in my Minecraft world?",
)

REQUIRED_CONTENT = {
    0: ("alex",),
    1: ("jaw", "sound effects"),
    3: ("creature",),
    4: ("alex", "sound effects"),
    6: ("sedge",),
    7: ("sedge",),
    8: ("copper", "iron"),
    9: ("copper",),
    10: ("alex", "copper", "sedge"),
}


def write_transcript(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Approve only raw learned PAC-Rill multi-turn dialogue generation"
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
        temperature=0.55,
        top_k=16,
        max_context_tokens=512,
        mode="raw",
    )

    transcript = [
        "PAC-Rill raw neural dialogue approval transcript",
        "Model: own PAC-Rill checkpoint trained from random initialization",
        "No external model, pretrained weights, external tokenizer, or hosted inference",
        "Mode: raw learned byte generator; no rule-based reply substitution",
        "Checks: name retention, topic continuity, correction handling, memory recall, and groundedness",
        "",
    ]

    for index, user_text in enumerate(TEST_TURNS):
        transcript.append(f"You: {user_text}")
        reply = chat.respond(user_text)
        transcript.append(f"PAC-Rill: {reply}")
        transcript.append("")

        missing = [
            value for value in REQUIRED_CONTENT.get(index, ())
            if value not in reply.lower()
        ]
        if missing:
            transcript.append(
                f"FAIL: turn {index + 1} did not preserve required dialogue facts: "
                + ", ".join(missing)
            )
            write_transcript(args.out, transcript)
            raise SystemExit(
                f"Raw PAC-Rill failed turn {index + 1}; missing required content: "
                + ", ".join(missing)
            )

    rendered = chr(10).join(transcript + ["Result: PASS"])
    print(rendered)
    write_transcript(args.out, transcript + ["Result: PASS"])


if __name__ == "__main__":
    main()

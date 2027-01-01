from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_smollm2 import SmolRillChatSession, load_model


def main() -> None:
    model, tokenizer, device = load_model(device_name="cpu")
    chat = SmolRillChatSession(
        model,
        tokenizer,
        device,
        max_new_tokens=48,
        temperature=0.0,
    )
    prompts = (
        "Hello. What is your name?",
        "What can you see in my Minecraft world?",
        "Why do you say you cannot see it?",
    )
    replies: list[str] = []
    for prompt in prompts:
        print(f"You: {prompt}")
        reply = chat.respond(prompt)
        replies.append(reply)
        print(f"PAC-Rill: {reply}")

    if chat.turn != len(prompts):
        raise AssertionError(f"Expected {len(prompts)} turns, got {chat.turn}")
    if not all(message["content"].isascii() for message in chat.messages):
        raise AssertionError("PAC-Rill produced non-ASCII conversation content")

    visibility_reply = replies[1].lower()
    required_phrases = (
        "cannot see",
        "not able to see",
        "no direct access",
        "observations supplied",
        "cannot observe",
        "do not have access",
    )
    if not any(phrase in visibility_reply for phrase in required_phrases):
        raise AssertionError(
            "PAC-Rill did not respect the world-visibility boundary: "
            + replies[1]
        )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .codec import ASSISTANT_ID, BOS_ID, END_MESSAGE_ID, SYSTEM_ID, USER_ID, ByteCodec
from .generate import generate_reply, load_model_checkpoint
from .model import PACRillLM, RillState
from .text_policy import validate_pac_ascii

CHAT_SYSTEM_PROMPT = "You are PAC-Rill, an experimental conversational speech model for a small Minecraft tribe. Speak in concise, natural English. Be curious, calm, and honest about uncertainty. Do not claim to see, own, remember, or do things unless the conversation states it. Never invent game items, places, or memories. Ask one relevant question when useful."
MAX_TURN_CHARS = 1000


class RillChatSession:
    """Experimental free-chat harness; not a replacement for PAC's cognitive core."""

    def __init__(
        self,
        model: PACRillLM,
        seed: int = 41,
        max_new_bytes: int = 160,
        temperature: float = 0.7,
        top_k: int = 16,
    ) -> None:
        if not 1 <= max_new_bytes <= 512:
            raise ValueError("max_new_bytes must be between 1 and 512")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        self.model = model
        self.seed = seed
        self.max_new_bytes = max_new_bytes
        self.temperature = temperature
        self.top_k = top_k
        self.state: RillState | None = None
        self.turn = 0

    def reset(self) -> None:
        self.state = None
        self.turn = 0

    def respond(self, user_text: str) -> str:
        if not isinstance(user_text, str):
            raise TypeError("user_text must be a string")
        if not user_text.strip():
            raise ValueError("Please enter a message")
        if len(user_text) > MAX_TURN_CHARS:
            raise ValueError(f"Messages are limited to {MAX_TURN_CHARS} characters")
        validate_pac_ascii(user_text, "user_text")

        prefix: list[int] = []
        if self.state is None:
            prefix.extend((BOS_ID, SYSTEM_ID, *ByteCodec.encode(CHAT_SYSTEM_PROMPT), END_MESSAGE_ID))
        prefix.extend((USER_ID, *ByteCodec.encode(user_text), END_MESSAGE_ID, ASSISTANT_ID))

        result = generate_reply(
            self.model,
            prefix,
            state=self.state,
            max_new_bytes=self.max_new_bytes,
            temperature=self.temperature,
            top_k=self.top_k,
            seed=self.seed + self.turn,
        )
        self.state = result.state
        self.turn += 1
        return result.output.decode("ascii", errors="strict")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talk to an experimental PAC-Rill checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-new-bytes", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--prompt", default=None, help="Send one message and exit")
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
        seed=args.seed,
        max_new_bytes=args.max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    def send(message: str) -> None:
        try:
            print(f"PAC-Rill: {chat.respond(message)}")
        except (ValueError, RuntimeError) as exc:
            print(f"[PAC-Rill could not answer: {exc}]")

    if args.prompt is not None:
        answer = chat.respond(args.prompt)
        if not answer.strip():
            raise RuntimeError("PAC-Rill produced an empty response during the smoke test")
        print(f"PAC-Rill: {answer}")
        return

    print("PAC-Rill experimental chat")
    print("English only. Commands: /reset, /quit")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nConversation closed.")
            break
        if not message:
            continue
        if message.lower() in {"/quit", "/exit"}:
            print("PAC-Rill: Goodbye.")
            break
        if message.lower() == "/reset":
            chat.reset()
            print("[Conversation state reset.]")
            continue
        send(message)


if __name__ == "__main__":
    main()

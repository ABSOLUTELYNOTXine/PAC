from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .codec import ASSISTANT_ID, ByteCodec
from .generate import MAX_PROMPT_TOKENS, generate_reply, load_model_checkpoint
from .model import PACRillLM, RillState
from .text_policy import validate_pac_ascii


CHAT_SYSTEM_PROMPT = (
    "You are PAC-Rill, a subject's dialogue voice in the PAC project. "
    "Speak natural, concise English. Follow the whole conversation and use "
    "details the user already supplied. Keep names, preferences, objects, "
    "decisions, and corrections distinct. A later correction replaces an "
    "earlier mistaken detail. Answer follow-up questions using the actual "
    "conversation, not a generic reply. If a reference is ambiguous, ask "
    "which one the user means. Do not invent Minecraft observations, items, "
    "entities, locations, events, actions, or memories. Admit when information "
    "is missing. You do not control the world or choose actions."
)
MAX_TURN_CHARS = 1000


class RillChatSession:
    """Own-model chat with an explicit, bounded transcript as its working context."""

    def __init__(
        self,
        model: PACRillLM,
        seed: int = 41,
        max_new_bytes: int = 192,
        temperature: float = 0.55,
        top_k: int = 16,
        max_context_tokens: int = MAX_PROMPT_TOKENS,
    ) -> None:
        if not 1 <= max_new_bytes <= 512:
            raise ValueError("max_new_bytes must be between 1 and 512")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if (
            not isinstance(max_context_tokens, int)
            or isinstance(max_context_tokens, bool)
            or not 128 <= max_context_tokens <= MAX_PROMPT_TOKENS
        ):
            raise ValueError(
                f"max_context_tokens must be between 128 and {MAX_PROMPT_TOKENS}"
            )
        self.model = model
        self.seed = seed
        self.max_new_bytes = max_new_bytes
        self.temperature = temperature
        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.state: RillState | None = None
        self.turn = 0
        self.messages: list[dict[str, str]] = self._initial_messages()

    @staticmethod
    def _initial_messages() -> list[dict[str, str]]:
        return [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]

    def reset(self) -> None:
        self.messages = self._initial_messages()
        self.state = None
        self.turn = 0

    def _build_prompt(
        self,
        user_text: str,
    ) -> tuple[list[dict[str, str]], list[int]]:
        retained = [dict(message) for message in self.messages]
        retained.append({"role": "user", "content": user_text})

        while True:
            prompt = ByteCodec.encode_messages(
                retained,
                add_bos=True,
                add_eos=False,
            )
            prompt.append(ASSISTANT_ID)
            if len(prompt) <= self.max_context_tokens:
                return retained, prompt

            if len(retained) <= 3:
                raise ValueError(
                    "The current message exceeds the available PAC-Rill context budget"
                )
            if (
                retained[0].get("role") != "system"
                or retained[1].get("role") != "user"
                or retained[2].get("role") != "assistant"
            ):
                raise RuntimeError("Conversation history cannot be trimmed safely")
            del retained[1:3]

    def respond(self, user_text: str) -> str:
        if not isinstance(user_text, str):
            raise TypeError("user_text must be a string")
        cleaned = user_text.strip()
        if not cleaned:
            raise ValueError("Please enter a message")
        if len(cleaned) > MAX_TURN_CHARS:
            raise ValueError(f"Messages are limited to {MAX_TURN_CHARS} characters")
        validate_pac_ascii(cleaned, "user_text")

        retained, prompt_tokens = self._build_prompt(cleaned)
        result = generate_reply(
            self.model,
            prompt_tokens,
            state=None,
            max_new_bytes=self.max_new_bytes,
            temperature=self.temperature,
            top_k=self.top_k,
            seed=self.seed + self.turn,
        )
        reply = result.output.decode("ascii", errors="strict")
        self.messages = retained + [{"role": "assistant", "content": reply}]
        self.state = result.state
        self.turn += 1
        return reply


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Talk to an experimental PAC-Rill checkpoint trained from random initialization"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-new-bytes", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--context-tokens", type=int, default=MAX_PROMPT_TOKENS)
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
        max_context_tokens=args.context_tokens,
    )

    def send(message: str) -> None:
        try:
            print(f"PAC-Rill: {chat.respond(message)}")
        except (ValueError, RuntimeError) as exc:
            print(f"[PAC-Rill could not answer: {exc}]")

    if args.prompt is not None:
        send(args.prompt)
        return

    print("PAC-Rill experimental chat")
    print("English only. Commands: /reset, /quit")
    print(
        f"Model: own PAC-Rill checkpoint | transcript context: {chat.max_context_tokens} tokens"
    )
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(chr(10) + "Conversation closed.")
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

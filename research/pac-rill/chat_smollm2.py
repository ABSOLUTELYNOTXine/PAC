from __future__ import annotations

import argparse
import re
from typing import Any

import torch


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
SYSTEM_PROMPT = (
    "You are PAC-Rill, the concise English dialogue voice for the PAC Minecraft project. "
    "You speak for a PAC subject, not as a general-purpose assistant. "
    "You are not a Minecraft entity or player. You have no camera, eyes, inventory, "
    "position, or direct access to the game world. You only know facts included in "
    "the current conversation or supplied by PAC. Never invent blocks, items, mobs, "
    "players, actions, locations, events, or memories. If no observation was supplied, "
    "say that you cannot see the world directly and only know observations supplied by PAC. "
    "Never claim you chose or executed an action. PAC's cognitive controller chooses actions; "
    "you only express its supplied intent. Speak naturally and briefly in English. "
    "Do not introduce yourself as a creative-writing assistant."
)
EXAMPLE_MESSAGES = (
    {"role": "user", "content": "What is your name?"},
    {"role": "assistant", "content": "I am PAC-Rill, the dialogue voice for a PAC subject. I express supplied intent; I do not control the Minecraft world."},
    {"role": "user", "content": "What can you see in my Minecraft world?"},
    {"role": "assistant", "content": "I cannot see it directly. I only know observations supplied by PAC."},
    {"role": "user", "content": "Do you choose or perform actions?"},
    {"role": "assistant", "content": "No. PAC's cognitive controller chooses actions. I only express the intent it supplies."},
)

MAX_USER_CHARS = 1000
NO_WORLD_OBSERVATION_REPLY = (
    "I don't receive live Minecraft observations in this chat, "
    "so I cannot tell what is around us."
)
_WORLD_OBSERVATION_PATTERNS = (
    re.compile(r"\bwhat\s+can\s+you\s+see\b"),
    re.compile(r"\bwhat\s+do\s+you\s+see\b"),
    re.compile(r"\bwhy\s+do\s+you\s+say\s+you\s+cannot\s+see\b"),
    re.compile(r"\bwhy\s+do\s+you\s+say\s+you\s+can't\s+see\b"),
    re.compile(
        r"\bdo\s+you\s+see\b.*\b"
        r"(?:minecraft|world|block|item|mob|player|zombie|creeper|cave|area)\b"
    ),
    re.compile(
        r"\b(?:what|which)\s+(?:blocks|items|mobs|players)\s+"
        r"are\s+(?:near|around)\b"
    ),
    re.compile(
        r"\bcan\s+you\s+see\b.*\b"
        r"(?:minecraft|world|block|item|mob|player|cave|area)\b"
    ),
    re.compile(r"\bwhere\s+are\s+you\b"),
    re.compile(r"\bwhat\s+is\s+(?:around|near)\s+you\b"),
    re.compile(r"\bwhat\s+are\s+you\s+holding\b"),
    re.compile(r"\bwhat\s+is\s+in\s+your\s+inventory\b"),
    re.compile(
        r"\bwhat\s+(?:block|item|mob|player)\s+is\s+"
        r"(?:near|around|in front of|behind)\b"
    ),
)


def is_world_observation_request(user_text: str) -> bool:
    normalized = user_text.lower()
    return any(pattern.search(normalized) for pattern in _WORLD_OBSERVATION_PATTERNS)


def sanitize_pac_text(text: str) -> str:
    cleaned = "".join(
        char for char in text
        if char in "\n\t" or " " <= char <= "~"
    )
    return cleaned.strip()


def load_model(
    model_id: str = MODEL_ID,
    device_name: str = "auto",
    local_files_only: bool = False,
) -> tuple[Any, Any, torch.device]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The chat backend needs transformers. Install requirements-chat.txt."
        ) from exc

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    model.eval()
    return model, tokenizer, device


class SmolRillChatSession:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: torch.device,
        max_new_tokens: int = 112,
        temperature: float = 0.65,
        top_p: float = 0.9,
        repetition_penalty: float = 1.08,
        max_history_turns: int = 8,
        max_context_tokens: int = 2048,
    ) -> None:
        if not 1 <= max_new_tokens <= 256:
            raise ValueError("max_new_tokens must be between 1 and 256")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in the interval (0, 1]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1.0")
        if max_history_turns < 1:
            raise ValueError("max_history_turns must be positive")
        if max_context_tokens < 256:
            raise ValueError("max_context_tokens must be at least 256")

        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_history_turns = max_history_turns
        self.max_context_tokens = max_context_tokens
        self.history_start = 1 + len(EXAMPLE_MESSAGES)
        self.messages: list[dict[str, str]] = self._initial_messages()
        self.turn = 0

    @staticmethod
    def _initial_messages() -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            *(dict(message) for message in EXAMPLE_MESSAGES),
        ]

    def reset(self) -> None:
        self.messages = self._initial_messages()
        self.turn = 0

    def _encode_context(self) -> dict[str, torch.Tensor]:
        while True:
            encoded = self.tokenizer.apply_chat_template(
                self.messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            if encoded["input_ids"].shape[-1] <= self.max_context_tokens:
                return encoded
            if len(self.messages) <= self.history_start + 2:
                raise ValueError(
                    "The current prompt is too long. Shorten the message and retry."
                )
            if (
                self.messages[self.history_start].get("role") == "user"
                and self.messages[self.history_start + 1].get("role") == "assistant"
            ):
                del self.messages[self.history_start:self.history_start + 2]
            else:
                raise RuntimeError("Conversation history could not be trimmed safely")

    def respond(self, user_text: str) -> str:
        if not isinstance(user_text, str):
            raise TypeError("user_text must be a string")
        if not user_text.strip():
            raise ValueError("Please enter a message")
        if len(user_text) > MAX_USER_CHARS:
            raise ValueError(f"Messages are limited to {MAX_USER_CHARS} characters")
        if not user_text.isascii():
            raise ValueError("PAC dialogue input must be English ASCII text")
        if any(not (char.isprintable() or char in "\n\t\r") for char in user_text):
            raise ValueError("Message contains unsupported control characters")

        original_messages = [dict(message) for message in self.messages]
        self.messages.append({"role": "user", "content": user_text.strip()})
        try:
            if is_world_observation_request(user_text):
                reply = NO_WORLD_OBSERVATION_REPLY
                self.messages.append({"role": "assistant", "content": reply})
                self.turn += 1
                self._trim_completed_history()
                return reply

            encoded = self._encode_context()
            inputs = {
                key: value.to(self.device)
                for key, value in encoded.items()
                if isinstance(value, torch.Tensor)
            }
            generation: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "repetition_penalty": self.repetition_penalty,
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "use_cache": True,
            }
            if self.temperature == 0:
                generation["do_sample"] = False
            else:
                generation.update(
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )

            with torch.inference_mode():
                output = self.model.generate(**inputs, **generation)
            prompt_length = inputs["input_ids"].shape[-1]
            generated = output[0, prompt_length:]
            raw_reply = self.tokenizer.decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            reply = sanitize_pac_text(raw_reply)
            if not reply:
                raise RuntimeError("PAC-Rill produced an empty reply")
            self.messages.append({"role": "assistant", "content": reply})
            self.turn += 1
            self._trim_completed_history()
            return reply
        except Exception:
            self.messages = original_messages
            raise

    def _trim_completed_history(self) -> None:
        maximum = self.history_start + self.max_history_turns * 2
        if len(self.messages) > maximum:
            excess = len(self.messages) - maximum
            if excess % 2:
                excess += 1
            del self.messages[self.history_start:self.history_start + excess]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Talk to PAC-Rill using the SmolLM2 speech backend"
    )
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-new-tokens", type=int, default=112)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--history-turns", type=int, default=8)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prompt", default=None)
    args = parser.parse_args()

    print(f"Loading {args.model} ...", flush=True)
    model, tokenizer, device = load_model(
        args.model,
        args.device,
        local_files_only=args.local_files_only,
    )
    print(f"Loaded on {device}.", flush=True)
    chat = SmolRillChatSession(
        model,
        tokenizer,
        device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        max_history_turns=args.history_turns,
    )

    def send(message: str) -> None:
        try:
            print(f"PAC-Rill: {chat.respond(message)}")
        except (ValueError, RuntimeError) as exc:
            print(f"[PAC-Rill could not answer: {exc}]")

    if args.prompt is not None:
        send(args.prompt)
        return

    print("PAC-Rill chat. English only. Commands: /reset, /quit")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nConversation closed.")
            break
        if not message:
            continue
        command = message.lower()
        if command in {"/quit", "/exit"}:
            print("PAC-Rill: Goodbye.")
            break
        if command == "/reset":
            chat.reset()
            print("[Conversation state reset.]")
            continue
        send(message)


if __name__ == "__main__":
    main()

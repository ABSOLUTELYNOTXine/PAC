from __future__ import annotations

from collections.abc import Iterable, Mapping

BOS_ID = 256
EOS_ID = 257
USER_ID = 258
ASSISTANT_ID = 259
SYSTEM_ID = 260
END_MESSAGE_ID = 261
VOCAB_SIZE = 262

ROLE_TO_ID = {
    "user": USER_ID,
    "assistant": ASSISTANT_ID,
    "system": SYSTEM_ID,
}


class ByteCodec:
    """Lossless UTF-8 byte codec with explicit document and message boundaries."""

    vocab_size = VOCAB_SIZE
    bos_id = BOS_ID
    eos_id = EOS_ID

    @staticmethod
    def encode(text: str, add_bos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        values = list(text.encode("utf-8", errors="strict"))
        return [BOS_ID, *values] if add_bos else values

    @staticmethod
    def encode_document(text: str) -> list[int]:
        return [BOS_ID, *ByteCodec.encode(text), EOS_ID]

    @staticmethod
    def encode_messages(
        messages: Iterable[Mapping[str, str]],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        result: list[int] = [BOS_ID] if add_bos else []
        count = 0
        for message in messages:
            if not isinstance(message, Mapping):
                raise TypeError("each message must be a mapping")
            role = message.get("role")
            content = message.get("content")
            if role not in ROLE_TO_ID:
                raise ValueError(f"unsupported message role: {role!r}")
            if not isinstance(content, str):
                raise TypeError("message content must be a string")
            result.append(ROLE_TO_ID[role])
            result.extend(content.encode("utf-8", errors="strict"))
            result.append(END_MESSAGE_ID)
            count += 1
        if count == 0:
            raise ValueError("a conversation must contain at least one message")
        if add_eos:
            result.append(EOS_ID)
        return result

    @staticmethod
    def encode_chat_prompt(text: str) -> list[int]:
        return [
            BOS_ID,
            USER_ID,
            *ByteCodec.encode(text),
            END_MESSAGE_ID,
            ASSISTANT_ID,
        ]

    @staticmethod
    def decode(values: Iterable[int], errors: str = "strict") -> str:
        token_ids = [int(value) for value in values]
        if any(value < 0 or value >= VOCAB_SIZE for value in token_ids):
            raise ValueError(f"token IDs must be in [0, {VOCAB_SIZE - 1}]")
        raw = bytes(value for value in token_ids if value <= 255)
        return raw.decode("utf-8", errors=errors)

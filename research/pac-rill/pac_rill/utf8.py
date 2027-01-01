from __future__ import annotations

import codecs
from codecs import IncrementalDecoder


def new_utf8_decoder() -> IncrementalDecoder:
    return codecs.getincrementaldecoder("utf-8")("strict")


def allowed_next_bytes(decoder: IncrementalDecoder) -> list[int]:
    """Return valid next UTF-8 bytes for the general-purpose codec."""
    pending = decoder.getstate()[0]
    if not pending:
        return list(range(0x00, 0x80)) + list(range(0xC2, 0xF5))

    lead = pending[0]
    if len(pending) == 1:
        if lead == 0xE0:
            return list(range(0xA0, 0xC0))
        if lead == 0xED:
            return list(range(0x80, 0xA0))
        if lead == 0xF0:
            return list(range(0x90, 0xC0))
        if lead == 0xF4:
            return list(range(0x80, 0x90))
    return list(range(0x80, 0xC0))


def allowed_pac_bytes(decoder: IncrementalDecoder) -> list[int]:
    """PAC speech is ASCII English, so generation is limited to printable ASCII and whitespace."""
    if has_pending_bytes(decoder):
        return []
    return [9, 10, 13, *range(0x20, 0x7F)]


def has_pending_bytes(decoder: IncrementalDecoder) -> bool:
    return bool(decoder.getstate()[0])

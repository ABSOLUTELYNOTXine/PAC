from __future__ import annotations

import codecs
import unicodedata
from codecs import IncrementalDecoder


def new_utf8_decoder() -> IncrementalDecoder:
    return codecs.getincrementaldecoder("utf-8")("strict")


def _base_allowed_bytes(decoder: IncrementalDecoder) -> list[int]:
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


def allowed_next_bytes(decoder: IncrementalDecoder) -> list[int]:
    """Return valid UTF-8 continuation bytes."""
    return _base_allowed_bytes(decoder)


def allowed_pac_bytes(decoder: IncrementalDecoder) -> list[int]:
    """Return valid UTF-8 bytes that cannot complete a non-Latin letter."""
    state = decoder.getstate()
    allowed: list[int] = []
    for candidate in _base_allowed_bytes(decoder):
        probe = new_utf8_decoder()
        probe.setstate(state)
        try:
            completed = probe.decode(bytes((candidate,)), final=False)
        except UnicodeDecodeError:
            continue
        forbidden = any(
            unicodedata.category(character).startswith("L")
            and "LATIN" not in unicodedata.name(character, "")
            for character in completed
        )
        if not forbidden:
            allowed.append(candidate)
    return allowed


def has_pending_bytes(decoder: IncrementalDecoder) -> bool:
    return bool(decoder.getstate()[0])

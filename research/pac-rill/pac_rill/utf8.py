from __future__ import annotations

import codecs
from codecs import IncrementalDecoder


def new_utf8_decoder() -> IncrementalDecoder:
    return codecs.getincrementaldecoder("utf-8")("strict")


def allowed_next_bytes(decoder: IncrementalDecoder) -> list[int]:
    """Return byte values that keep the current UTF-8 prefix valid."""
    state = decoder.getstate()
    allowed: list[int] = []
    for candidate in range(256):
        probe = new_utf8_decoder()
        probe.setstate(state)
        try:
            probe.decode(bytes((candidate,)), final=False)
        except UnicodeDecodeError:
            continue
        allowed.append(candidate)
    return allowed


def has_pending_bytes(decoder: IncrementalDecoder) -> bool:
    state = decoder.getstate()
    return bool(state[0])

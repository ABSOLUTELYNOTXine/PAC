from __future__ import annotations

import unicodedata


def validate_latin_script(text: str, field_name: str = "text") -> None:
    """Reject non-Latin letters; this is a script guard, not an English-language detector."""
    for index, character in enumerate(text):
        if not unicodedata.category(character).startswith("L"):
            continue
        name = unicodedata.name(character, "")
        if "LATIN" not in name:
            raise ValueError(
                f"{field_name} contains a non-Latin letter at character {index}: U+{ord(character):04X}"
            )


def is_latin_script_fragment(text: str) -> bool:
    try:
        validate_latin_script(text)
        return True
    except ValueError:
        return False

from __future__ import annotations


def validate_pac_ascii(text: str, field_name: str = "text") -> None:
    """Enforce PAC's ASCII English content boundary and reject control characters."""
    for index, character in enumerate(text):
        codepoint = ord(character)
        if codepoint > 0x7F:
            raise ValueError(
                f"{field_name} must be ASCII English text; found U+{codepoint:04X} at character {index}"
            )
        if not character.isprintable() and character not in "\n\r\t":
            raise ValueError(
                f"{field_name} contains a disallowed control character at character {index}"
            )

BOS_ID = 256
VOCAB_SIZE = 257


class ByteCodec:
    vocab_size = VOCAB_SIZE
    bos_id = BOS_ID

    @staticmethod
    def encode(text: str, add_bos: bool = False) -> list[int]:
        values = list(text.encode("utf-8"))
        if add_bos:
            values.insert(0, BOS_ID)
        return values

    @staticmethod
    def decode(values: list[int], errors: str = "replace") -> str:
        raw = bytes(value for value in values if 0 <= value < 256)
        return raw.decode("utf-8", errors=errors)

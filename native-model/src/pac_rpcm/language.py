from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn


BYTE_VOCAB_SIZE = 259
BOS_TOKEN = 256
EOS_TOKEN = 257
PAD_TOKEN = 258
LANGUAGE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PACLanguageConfig:
    """Dimensions of PAC's train-from-scratch byte-level language generator."""

    vocab_size: int = BYTE_VOCAB_SIZE
    hidden_size: int = 128
    layers: int = 2

    def __post_init__(self) -> None:
        if self.vocab_size != BYTE_VOCAB_SIZE:
            raise ValueError("PAC language schema v1 uses exactly 259 tokens")
        if self.hidden_size < 32 or self.layers < 1 or self.layers > 4:
            raise ValueError("hidden_size must be >=32 and layers must be in [1,4]")


class PACLanguageOutput(NamedTuple):
    logits: Tensor
    next_state: Tensor


class PACByteTokenizer:
    """Reversible UTF-8 byte tokenizer; no external vocabulary or tokenizer."""

    vocab_size = BYTE_VOCAB_SIZE
    bos_token = BOS_TOKEN
    eos_token = EOS_TOKEN
    pad_token = PAD_TOKEN

    @staticmethod
    def encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        values = list(text.encode("utf-8"))
        if add_bos:
            values.insert(0, BOS_TOKEN)
        if add_eos:
            values.append(EOS_TOKEN)
        return values

    @staticmethod
    def decode(tokens: list[int] | tuple[int, ...]) -> str:
        raw = bytearray()
        for token in tokens:
            value = int(token)
            if 0 <= value <= 255:
                raw.append(value)
            elif value in (BOS_TOKEN, EOS_TOKEN, PAD_TOKEN):
                continue
            else:
                raise ValueError(f"token id {value} is outside PAC byte vocabulary")
        return bytes(raw).decode("utf-8", errors="replace")


class PACLanguageModel(nn.Module):
    """Two-layer recurrent byte language model, initialized and trained from scratch.

    Each subject supplies a bounded context built from its own memories, beliefs,
    relationship estimates and the current utterance. The recurrent state is
    used for autoregressive continuation; no pretrained weights are loaded.
    """

    def __init__(self, config: PACLanguageConfig = PACLanguageConfig()) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.recurrent = nn.GRU(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.layers,
            batch_first=True,
            dropout=0.0,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.vocab_size),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.035)
        for name, parameter in self.recurrent.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                nn.init.orthogonal_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)
        final = self.output[-1]
        nn.init.xavier_uniform_(final.weight)
        nn.init.zeros_(final.bias)

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> Tensor:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        target_device = torch.device(device) if device is not None else self.embedding.weight.device
        return torch.zeros(
            self.config.layers,
            batch_size,
            self.config.hidden_size,
            device=target_device,
            dtype=self.embedding.weight.dtype,
        )

    def forward(self, token_ids: Tensor, initial_state: Tensor | None = None) -> PACLanguageOutput:
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise ValueError("token_ids must have shape [batch, sequence] with sequence >= 1")
        if token_ids.dtype != torch.long:
            raise ValueError("token_ids must use torch.int64")
        batch = token_ids.shape[0]
        if initial_state is None:
            state = self.initial_state(batch, token_ids.device)
        else:
            expected = (self.config.layers, batch, self.config.hidden_size)
            if tuple(initial_state.shape) != expected:
                raise ValueError(f"initial_state must have shape {expected}")
            if initial_state.device != token_ids.device:
                raise ValueError("initial_state and token_ids must share a device")
            state = initial_state

        embedded = self.embedding(token_ids)
        recurrent_output, next_state = self.recurrent(embedded, state)
        logits = self.output(recurrent_output)
        return PACLanguageOutput(logits=logits, next_state=next_state)

    @torch.no_grad()
    def prime(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Process a complete context and return its last-token logits and state."""
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise ValueError("context token_ids must contain at least one token")
        output = self.forward(token_ids)
        return output.logits[:, -1, :], output.next_state

    def checkpoint_config(self) -> dict[str, int]:
        return asdict(self.config)

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .codec import VOCAB_SIZE


@dataclass(frozen=True)
class PACRillConfig:
    d_model: int = 48
    memory_window: int = 8
    microsteps: int = 2
    vocab_size: int = VOCAB_SIZE

    def validate(self) -> None:
        if self.d_model < 8:
            raise ValueError("d_model must be at least 8")
        if self.memory_window < 1:
            raise ValueError("memory_window must be at least 1")
        if self.microsteps < 1:
            raise ValueError("microsteps must be at least 1")
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError(f"This byte codec requires vocab_size={VOCAB_SIZE}")


class RillState(NamedTuple):
    fast: Tensor
    slow: Tensor
    event: Tensor
    ring: Tensor


class PACRillLM(nn.Module):
    """PAC-Rill: a compact, byte-level, surprise-gated recurrent language model."""

    def __init__(self, config: PACRillConfig | None = None) -> None:
        super().__init__()
        self.config = config or PACRillConfig()
        self.config.validate()
        d = self.config.d_model
        w = self.config.memory_window

        self.byte = nn.Embedding(self.config.vocab_size, d)
        self.input_map = nn.Linear(d, d, bias=False)
        self.fast_map = nn.Linear(d, d, bias=False)
        self.slow_map = nn.Linear(d, d, bias=False)
        self.error_map = nn.Linear(d, d, bias=False)
        self.event_map = nn.Linear(d, d, bias=False)
        self.gate_map = nn.Linear(d * 4, d, bias=True)
        self.predict_map = nn.Linear(d, d, bias=False)
        self.output_bias = nn.Parameter(torch.zeros(self.config.vocab_size))
        self.age_logits = nn.Parameter(torch.linspace(-1.5, 0.0, w))
        self.memory_gain = nn.Parameter(torch.tensor(0.35))
        self.slow_decay_logit = nn.Parameter(torch.tensor(4.0))
        self.event_decay_logit = nn.Parameter(torch.tensor(1.5))
        self.surprise_threshold_logit = nn.Parameter(torch.tensor(-1.2))
        self.surprise_gain_raw = nn.Parameter(torch.tensor(1.5))
        self.event_output_gain = nn.Parameter(torch.tensor(0.2))
        self.slow_output_gain = nn.Parameter(torch.tensor(0.35))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.byte.weight, mean=0.0, std=0.035)
        for module in (
            self.input_map,
            self.fast_map,
            self.slow_map,
            self.error_map,
            self.event_map,
            self.gate_map,
            self.predict_map,
        ):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.gate_map.bias.fill_(-0.35)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def config_dict(self) -> dict[str, int]:
        return asdict(self.config)

    def initial_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> RillState:
        device = device if device is not None else self.byte.weight.device
        dtype = dtype if dtype is not None else self.byte.weight.dtype
        shape = (batch_size, self.config.d_model)
        return RillState(
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(
                batch_size,
                self.config.memory_window,
                self.config.d_model,
                device=device,
                dtype=dtype,
            ),
        )

    def _validate_state(self, state: RillState, batch_size: int) -> None:
        d = self.config.d_model
        expected = (
            (batch_size, d),
            (batch_size, d),
            (batch_size, d),
            (batch_size, self.config.memory_window, d),
        )
        for name, value, shape in zip(RillState._fields, state, expected):
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"state.{name} has shape {tuple(value.shape)}, expected {shape}"
                )

    def forward(
        self,
        input_ids: Tensor,
        state: RillState | None = None,
    ) -> tuple[Tensor, RillState]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long")
        if input_ids.shape[1] < 1:
            raise ValueError("sequence length must be at least 1")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError(f"input_ids must be in [0, {self.config.vocab_size - 1}]")

        batch_size = input_ids.shape[0]
        state = state if state is not None else self.initial_state(batch_size, input_ids.device)
        self._validate_state(state, batch_size)
        fast, slow, event, ring = state
        age_weights = torch.softmax(self.age_logits, dim=0).view(1, -1, 1)
        slow_decay = torch.sigmoid(self.slow_decay_logit)
        event_decay = torch.sigmoid(self.event_decay_logit)
        surprise_threshold = torch.sigmoid(self.surprise_threshold_logit)
        surprise_gain = F.softplus(self.surprise_gain_raw) + 1.0

        outputs: list[Tensor] = []
        for token_index in range(input_ids.shape[1]):
            current = self.byte(input_ids[:, token_index])
            local_memory = torch.sum(ring * age_weights, dim=1)
            memory_input = current + self.memory_gain * local_memory

            predicted_input = torch.tanh(self.predict_map(fast + slow))
            residual = current - predicted_input
            surprise = residual.abs().mean(dim=-1, keepdim=True)
            event_gate = torch.sigmoid((surprise - surprise_threshold) * surprise_gain)

            for _ in range(self.config.microsteps):
                candidate = torch.tanh(
                    self.input_map(memory_input)
                    + self.fast_map(fast)
                    + self.slow_map(slow)
                    + self.error_map(residual)
                    + self.event_map(event)
                )
                gate_input = torch.cat((memory_input, fast, residual, event), dim=-1)
                update_gate = torch.sigmoid(self.gate_map(gate_input))
                fast = fast + update_gate * (candidate - fast)

            event = event_decay * event + (1.0 - event_decay) * event_gate * residual
            slow = slow_decay * slow + (1.0 - slow_decay) * fast
            representation = (
                fast
                + self.slow_output_gain * slow
                + self.event_output_gain * event
                + 0.25 * local_memory
            )
            logits = F.linear(representation, self.byte.weight, self.output_bias)
            outputs.append(logits)
            ring = torch.cat((ring[:, 1:, :], current.unsqueeze(1)), dim=1)

        return torch.stack(outputs, dim=1), RillState(fast, slow, event, ring)

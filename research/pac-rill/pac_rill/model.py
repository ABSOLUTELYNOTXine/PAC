from __future__ import annotations

import math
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

    def detach(self) -> "RillState":
        return RillState(*(value.detach() for value in self))

    def to(self, device: torch.device | str) -> "RillState":
        return RillState(*(value.to(device) for value in self))


class PACRillLM(nn.Module):
    """Compact byte-level recurrent language model for PAC's speech layer."""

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
        self.memory_query = nn.Linear(d, d, bias=False)
        self.memory_key = nn.Linear(d, d, bias=False)
        self.memory_value = nn.Linear(d, d, bias=False)

        self.output_bias = nn.Parameter(torch.zeros(self.config.vocab_size))
        self.age_logits = nn.Parameter(torch.linspace(-1.5, 0.0, w))
        self.memory_gain = nn.Parameter(torch.tensor(0.35))
        self.slow_decay_logit = nn.Parameter(torch.tensor(4.0))
        self.event_decay_logit = nn.Parameter(torch.tensor(1.5))
        self.surprise_threshold_raw = nn.Parameter(torch.tensor(-3.0))
        self.surprise_gain_raw = nn.Parameter(torch.tensor(2.0))
        self.event_output_gain = nn.Parameter(torch.tensor(0.2))
        self.slow_output_gain = nn.Parameter(torch.tensor(0.35))
        self.logit_scale = nn.Parameter(torch.tensor(math.sqrt(d)))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.byte.weight, mean=0.0, std=0.08)
        for module in (
            self.input_map,
            self.fast_map,
            self.slow_map,
            self.error_map,
            self.event_map,
            self.gate_map,
            self.predict_map,
            self.memory_query,
            self.memory_key,
            self.memory_value,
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
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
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
        if not isinstance(state, RillState):
            raise TypeError("state must be a RillState instance")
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
            if value.device != self.byte.weight.device:
                raise ValueError(f"state.{name} is on a different device from the model")
            if value.dtype != self.byte.weight.dtype:
                raise ValueError(f"state.{name} has a different dtype from the model")

    def step(
        self,
        input_ids: Tensor,
        state: RillState,
        return_aux: bool = False,
    ) -> tuple[Tensor, RillState, Tensor | None]:
        """Process exactly one token per batch row; suitable for ONNX export."""
        if input_ids.ndim != 1:
            raise ValueError("step input_ids must have shape [batch]")
        if input_ids.dtype != torch.long:
            raise TypeError("step input_ids must use torch.long")
        if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
            if input_ids.shape[0] < 1:
                raise ValueError("step batch must not be empty")
        if input_ids.device != self.byte.weight.device:
            raise ValueError("step input_ids and model must be on the same device")
        if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
            self._validate_state(state, input_ids.shape[0])
            if bool(torch.any(input_ids < 0)) or bool(torch.any(input_ids >= self.config.vocab_size)):
                raise ValueError(f"step input_ids must be in [0, {self.config.vocab_size - 1}]")

        current = self.byte(input_ids)
        fast, slow, event, ring = state
        query = self.memory_query(fast + slow + event)
        keys = self.memory_key(ring)
        values = self.memory_value(ring)
        attention_scores = torch.sum(
            keys * query.unsqueeze(1),
            dim=-1,
        ) / math.sqrt(self.config.d_model)
        attention_scores = attention_scores + self.age_logits.view(1, -1)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        local_memory = torch.sum(
            values * attention_weights.unsqueeze(-1),
            dim=1,
        )
        memory_input = current + self.memory_gain * local_memory

        predicted_input = self.predict_map(fast + slow)
        residual = current - predicted_input
        surprise = torch.sqrt(residual.square().mean(dim=-1, keepdim=True) + 1e-8)
        threshold = F.softplus(self.surprise_threshold_raw)
        gain = F.softplus(self.surprise_gain_raw) + 1.0
        event_gate = torch.sigmoid((surprise - threshold) * gain)

        slow_decay = torch.sigmoid(self.slow_decay_logit)
        event_decay = torch.sigmoid(self.event_decay_logit)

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
        scale = self.logit_scale.clamp(min=0.1, max=32.0)
        logits = F.linear(representation * scale, self.byte.weight, self.output_bias)

        auxiliary_prediction_loss = None
        if return_aux:
            auxiliary_prediction_loss = (
                predicted_input - current.detach()
            ).square().mean(dim=-1)

        ring = torch.cat((ring[:, 1:, :], current.unsqueeze(1)), dim=1)
        next_state = RillState(fast, slow, event, ring)
        return logits, next_state, auxiliary_prediction_loss

    def forward(
        self,
        input_ids: Tensor,
        state: RillState | None = None,
        return_aux: bool = False,
    ) -> tuple[Tensor, RillState] | tuple[Tensor, RillState, Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must use torch.long")
        if input_ids.shape[1] < 1:
            raise ValueError("sequence length must be at least 1")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError(f"input_ids must be in [0, {self.config.vocab_size - 1}]")

        batch_size = input_ids.shape[0]
        state = state if state is not None else self.initial_state(batch_size)
        self._validate_state(state, batch_size)

        outputs: list[Tensor] = []
        auxiliary: list[Tensor] = []
        for token_index in range(input_ids.shape[1]):
            logits, state, auxiliary_loss = self.step(
                input_ids[:, token_index],
                state,
                return_aux=return_aux,
            )
            outputs.append(logits)
            if return_aux:
                if auxiliary_loss is None:
                    raise RuntimeError("Auxiliary prediction loss was not produced")
                auxiliary.append(auxiliary_loss)

        logits_tensor = torch.stack(outputs, dim=1)
        if return_aux:
            return logits_tensor, state, torch.stack(auxiliary, dim=1)
        return logits_tensor, state

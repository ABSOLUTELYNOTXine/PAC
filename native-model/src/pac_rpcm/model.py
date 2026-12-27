from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RPCMConfig:
    """Dimensions of one small PAC predictive core.

    Observations and action vectors are normalized to [-1, 1] by the
    Minecraft sensory adapter. The network is initialized from scratch.
    """

    observation_size: int = 128
    action_size: int = 12
    hidden_size: int = 128

    def __post_init__(self) -> None:
        if self.observation_size < 1 or self.action_size < 1 or self.hidden_size < 1:
            raise ValueError("RPCM dimensions must be positive")


class RPCMOutput(NamedTuple):
    predicted_observations: Tensor
    predicted_log_variance: Tensor
    attention_salience: Tensor
    final_state: Tensor


class RecurrentPredictiveCore(nn.Module):
    """A train-from-scratch recurrent model for action-conditioned prediction.

    At each step it receives the current sensory vector and the motor action
    applied from that state. A GRU recurrently integrates the sequence and
    predicts the next sensory vector. It also estimates prediction uncertainty
    and a salience signal from the resulting recurrent state.

    This module is not a complete agent. It contains no goals, dialogue scripts,
    pretrained weights, language model or claim of consciousness.
    """

    def __init__(self, config: RPCMConfig = RPCMConfig()) -> None:
        super().__init__()
        self.config = config
        self.observation_encoder = nn.Sequential(
            nn.Linear(config.observation_size, config.hidden_size),
            nn.Tanh(),
        )
        self.action_encoder = nn.Linear(config.action_size, config.hidden_size, bias=False)
        self.recurrent = nn.GRUCell(config.hidden_size, config.hidden_size)
        self.prediction_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, config.observation_size),
            nn.Tanh(),
        )
        self.uncertainty_head = nn.Linear(config.hidden_size, 1)
        self.attention_head = nn.Linear(config.hidden_size, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.recurrent.weight_hh)
        nn.init.xavier_uniform_(self.recurrent.weight_ih)
        nn.init.zeros_(self.recurrent.bias_hh)
        nn.init.zeros_(self.recurrent.bias_ih)

    def forward(
        self,
        observations: Tensor,
        actions: Tensor,
        initial_state: Tensor | None = None,
    ) -> RPCMOutput:
        if observations.ndim != 3 or actions.ndim != 3:
            raise ValueError("observations and actions must have shape [batch, time, features]")
        batch, steps, observation_size = observations.shape
        if steps < 1:
            raise ValueError("sequence length must be at least one")
        if observation_size != self.config.observation_size:
            raise ValueError("unexpected observation feature size")
        if actions.shape != (batch, steps, self.config.action_size):
            raise ValueError("actions must align with observations and configured action size")
        if actions.device != observations.device or actions.dtype != observations.dtype:
            raise ValueError("observations and actions must share device and dtype")

        if initial_state is None:
            state = observations.new_zeros(batch, self.config.hidden_size)
        else:
            if initial_state.shape != (batch, self.config.hidden_size):
                raise ValueError("initial_state has an unexpected shape")
            state = initial_state

        predictions: list[Tensor] = []
        log_variances: list[Tensor] = []
        saliences: list[Tensor] = []

        for index in range(steps):
            encoded_observation = self.observation_encoder(observations[:, index, :])
            encoded_action = self.action_encoder(actions[:, index, :])
            recurrent_input = torch.tanh(encoded_observation + encoded_action)
            state = self.recurrent(recurrent_input, state)
            predictions.append(self.prediction_head(state))
            log_variances.append(self.uncertainty_head(state).clamp(-6.0, 3.0))
            saliences.append(torch.sigmoid(self.attention_head(state)))

        return RPCMOutput(
            predicted_observations=torch.stack(predictions, dim=1),
            predicted_log_variance=torch.stack(log_variances, dim=1),
            attention_salience=torch.stack(saliences, dim=1),
            final_state=state,
        )

    @torch.no_grad()
    def step(self, observation: Tensor, action: Tensor, state: Tensor | None = None) -> RPCMOutput:
        """Single-step convenience method; the batch dimension is retained."""
        if observation.ndim != 2 or action.ndim != 2:
            raise ValueError("single-step inputs must have shape [batch, features]")
        return self.forward(observation.unsqueeze(1), action.unsqueeze(1), state)

from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple
import torch
from torch import Tensor, nn

@dataclass(frozen=True)
class PACBrainConfig:
    observation_size: int = 128
    action_size: int = 12
    hidden_size: int = 128
    memory_slots: int = 32
    memory_temperature: float = 0.20
    workspace_temperature: float = 0.75

    def __post_init__(self) -> None:
        if self.observation_size != 128 or self.action_size != 12:
            raise ValueError("PAC Lab sensory schema v2 is fixed at 128 observations and 12 actions")
        if self.hidden_size < 16 or self.memory_slots < 2:
            raise ValueError("hidden_size must be >=16 and memory_slots >=2")
        if self.memory_temperature <= 0 or self.workspace_temperature <= 0:
            raise ValueError("attention temperatures must be positive")


class PACBrainState(NamedTuple):
    self_state: Tensor
    world_state: Tensor
    recurrent_state: Tensor
    memory_keys: Tensor
    memory_values: Tensor
    memory_valid: Tensor
    memory_cursor: Tensor


class PACBrainOutput(NamedTuple):
    predicted_observations: Tensor
    predicted_log_variance: Tensor
    attention_salience: Tensor
    workspace_weights: Tensor
    modality_surprise: Tensor
    self_states: Tensor
    world_states: Tensor
    recurrent_states: Tensor
    recalled_memory: Tensor
    final_state: PACBrainState


class PACBrain(nn.Module):
    """Integrated recurrent predictive architecture for one persistent subject."""

    SELF_SLICE = slice(0, 17)
    VISION_SLICE = slice(17, 107)
    RETICLE_SLICE = slice(107, 117)
    FEEDBACK_SLICE = slice(117, 128)

    def __init__(self, config: PACBrainConfig = PACBrainConfig()) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.self_encoder = self._encoder(17, h)
        self.vision_encoder = self._encoder(90, h)
        self.reticle_encoder = self._encoder(10, h)
        self.feedback_encoder = self._encoder(11, h)
        self.action_encoder = self._encoder(config.action_size, h)
        self.workspace_scorers = nn.ModuleList([nn.Linear(h, 1) for _ in range(4)])
        self.workspace_norm = nn.LayerNorm(h)
        self.self_recurrent = nn.GRUCell(h, h)
        self.world_recurrent = nn.GRUCell(h * 2, h)
        self.integrator = nn.Sequential(nn.Linear(h * 4, h), nn.Tanh(), nn.LayerNorm(h))
        self.global_recurrent = nn.GRUCell(h, h)
        self.memory_query = nn.Linear(h, h, bias=False)
        self.memory_key = nn.Linear(h, h, bias=False)
        self.memory_value = nn.Linear(h, h, bias=False)
        self.memory_gate = nn.Sequential(nn.Linear(h * 2, h), nn.Sigmoid())
        self.memory_norm = nn.LayerNorm(h)
        self.prediction_head = nn.Sequential(
            nn.Linear(h * 2, h * 2), nn.GELU(), nn.LayerNorm(h * 2),
            nn.Linear(h * 2, config.observation_size), nn.Tanh()
        )
        self.uncertainty_head = nn.Linear(h * 2, 1)
        self.salience_head = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Linear(h, 1))
        self.modality_surprise_head = nn.Linear(h, 4)
        self.reset_parameters()

    @staticmethod
    def _encoder(input_size: int, hidden_size: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.GELU(), nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size), nn.Tanh()
        )

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for recurrent in (self.self_recurrent, self.world_recurrent, self.global_recurrent):
            nn.init.orthogonal_(recurrent.weight_hh)
            nn.init.xavier_uniform_(recurrent.weight_ih)
            nn.init.zeros_(recurrent.bias_hh)
            nn.init.zeros_(recurrent.bias_ih)
        # Residual prediction starts at the persistence baseline, then learns
        # only the change supported by action-conditioned experience.
        prediction_output = self.prediction_head[-2]
        nn.init.zeros_(prediction_output.weight)
        nn.init.zeros_(prediction_output.bias)

    def initial_state(self, batch_size: int, device=None,
                      dtype: torch.dtype = torch.float32) -> PACBrainState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        device = torch.device(device) if device is not None else next(self.parameters()).device
        h, slots = self.config.hidden_size, self.config.memory_slots
        return PACBrainState(
            torch.zeros(batch_size, h, device=device, dtype=dtype),
            torch.zeros(batch_size, h, device=device, dtype=dtype),
            torch.zeros(batch_size, h, device=device, dtype=dtype),
            torch.zeros(batch_size, slots, h, device=device, dtype=dtype),
            torch.zeros(batch_size, slots, h, device=device, dtype=dtype),
            torch.zeros(batch_size, slots, device=device, dtype=torch.bool),
            torch.zeros(batch_size, device=device, dtype=torch.long)
        )

    def _validate_state(self, state: PACBrainState, batch: int, reference: Tensor) -> None:
        h, slots = self.config.hidden_size, self.config.memory_slots
        expected = {
            "self_state": (batch, h), "world_state": (batch, h),
            "recurrent_state": (batch, h), "memory_keys": (batch, slots, h),
            "memory_values": (batch, slots, h), "memory_valid": (batch, slots),
            "memory_cursor": (batch,)
        }
        for name, shape in expected.items():
            value = getattr(state, name)
            if tuple(value.shape) != shape:
                raise ValueError(f"state.{name} must have shape {shape}")
            if value.device != reference.device:
                raise ValueError(f"state.{name} must be on the same device as observations")
        for name in ("self_state", "world_state", "recurrent_state", "memory_keys", "memory_values"):
            if getattr(state, name).dtype != reference.dtype:
                raise ValueError(f"state.{name} must match observation dtype")
        if state.memory_valid.dtype != torch.bool or state.memory_cursor.dtype != torch.long:
            raise ValueError("memory_valid and memory_cursor must use bool and long dtypes")
        # The persistent cursor is validated at the Python boundary. Avoid a
        # data-dependent Python branch while torch.export captures the graph.
        compiling = torch.compiler.is_compiling() if hasattr(torch, "compiler") else False
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        if not compiling and not tracing:
            if torch.any(state.memory_cursor < 0) or torch.any(state.memory_cursor >= slots):
                raise ValueError("memory_cursor is outside the memory ring")

    def _read_memory(self, query: Tensor, state: PACBrainState) -> tuple[Tensor, Tensor]:
        query_key = self.memory_query(query)
        scores = torch.einsum("bmh,bh->bm", state.memory_keys, query_key)
        scores = scores / (self.config.memory_temperature * (self.config.hidden_size ** 0.5))
        scores = scores.masked_fill(~state.memory_valid, -1.0e4)
        weights = torch.softmax(scores, dim=-1) * state.memory_valid.to(query.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        recalled = torch.einsum("bm,bmh->bh", weights, state.memory_values)
        return recalled, weights

    def _write_memory(self, key_source: Tensor, value_source: Tensor,
                      state: PACBrainState) -> PACBrainState:
        """Write one episode per subject using export-friendly tensor operations."""
        key, value = self.memory_key(key_source), self.memory_value(value_source)
        write_mask = torch.nn.functional.one_hot(
            state.memory_cursor, num_classes=self.config.memory_slots
        ).to(dtype=key_source.dtype)
        keep_mask = 1.0 - write_mask

        keys = state.memory_keys * keep_mask.unsqueeze(-1) + key.unsqueeze(1) * write_mask.unsqueeze(-1)
        values = state.memory_values * keep_mask.unsqueeze(-1) + value.unsqueeze(1) * write_mask.unsqueeze(-1)
        valid = state.memory_valid | write_mask.to(dtype=torch.bool)
        cursor = torch.remainder(state.memory_cursor + 1, self.config.memory_slots)
        return PACBrainState(state.self_state, state.world_state, state.recurrent_state,
                             keys, values, valid, cursor)

    def forward(self, observations: Tensor, actions: Tensor,
                initial_state: PACBrainState | None = None) -> PACBrainOutput:
        if observations.ndim != 3 or actions.ndim != 3:
            raise ValueError("observations/actions must have shape [batch,time,features]")
        batch, steps, obs_size = observations.shape
        if steps < 1 or obs_size != self.config.observation_size:
            raise ValueError("observation shape does not match PAC sensory schema")
        if actions.shape != (batch, steps, self.config.action_size):
            raise ValueError("actions must align with observations and configured motor schema")
        if actions.device != observations.device or actions.dtype != observations.dtype:
            raise ValueError("observations and actions must share device and dtype")
        compiling = torch.compiler.is_compiling() if hasattr(torch, "compiler") else False
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        if not compiling and not tracing:
            if not torch.isfinite(observations).all() or not torch.isfinite(actions).all():
                raise ValueError("observations/actions must be finite")
        state = initial_state if initial_state is not None else self.initial_state(
            batch, observations.device, observations.dtype
        )
        self._validate_state(state, batch, observations)

        predictions, variances, saliences = [], [], []
        workspace_history, surprise_history = [], []
        self_history, world_history, recurrent_history, memory_history = [], [], [], []

        for index in range(steps):
            observation, action = observations[:, index], actions[:, index]
            self_input = self.self_encoder(observation[:, self.SELF_SLICE])
            vision_input = self.vision_encoder(observation[:, self.VISION_SLICE])
            reticle_input = self.reticle_encoder(observation[:, self.RETICLE_SLICE])
            feedback_input = self.feedback_encoder(observation[:, self.FEEDBACK_SLICE])
            action_input = self.action_encoder(action)

            pre_query = state.recurrent_state + self_input
            memory_recall, _ = self._read_memory(pre_query, state)
            gate = self.memory_gate(torch.cat((pre_query, memory_recall), dim=-1))
            memory_context = self.memory_norm(gate * memory_recall + (1.0 - gate) * pre_query)

            modalities = (self_input, vision_input, reticle_input, feedback_input)
            scores = torch.cat(
                [scorer(stream) for scorer, stream in zip(self.workspace_scorers, modalities)], dim=-1
            )
            workspace_weights = torch.softmax(scores / self.config.workspace_temperature, dim=-1)
            workspace = sum(modalities[i] * workspace_weights[:, i:i + 1] for i in range(4))
            workspace = self.workspace_norm(workspace + memory_context)

            self_state = self.self_recurrent(torch.tanh(self_input + feedback_input), state.self_state)
            world_state = self.world_recurrent(
                torch.cat((torch.tanh(vision_input + reticle_input), action_input), dim=-1),
                state.world_state
            )
            integrated = self.integrator(torch.cat(
                (workspace, self_state, world_state, memory_context), dim=-1
            ))
            recurrent_state = self.global_recurrent(integrated, state.recurrent_state)
            prediction_context = torch.cat((recurrent_state, memory_context), dim=-1)

            predicted_delta = self.prediction_head(prediction_context)
            predictions.append(torch.clamp(observation + predicted_delta, -1.0, 1.0))
            variances.append(self.uncertainty_head(prediction_context).clamp(-6.0, 3.0))
            saliences.append(torch.sigmoid(self.salience_head(prediction_context)))
            workspace_history.append(workspace_weights)
            surprise_history.append(torch.softmax(self.modality_surprise_head(recurrent_state), dim=-1))
            self_history.append(self_state)
            world_history.append(world_state)
            recurrent_history.append(recurrent_state)
            memory_history.append(memory_recall)

            state = PACBrainState(
                self_state, world_state, recurrent_state, state.memory_keys,
                state.memory_values, state.memory_valid, state.memory_cursor
            )
            state = self._write_memory(recurrent_state, recurrent_state, state)

        return PACBrainOutput(
            torch.stack(predictions, dim=1), torch.stack(variances, dim=1),
            torch.stack(saliences, dim=1), torch.stack(workspace_history, dim=1),
            torch.stack(surprise_history, dim=1), torch.stack(self_history, dim=1),
            torch.stack(world_history, dim=1), torch.stack(recurrent_history, dim=1),
            torch.stack(memory_history, dim=1), state
        )

    def export_subject_state(self, state: PACBrainState) -> dict[str, object]:
        batch = state.self_state.shape[0]
        self._validate_state(state, batch, state.self_state)
        return {
            "state_schema_version": 1, "batch_size": batch,
            "hidden_size": self.config.hidden_size, "memory_slots": self.config.memory_slots,
            "self_state": state.self_state.detach().cpu().clone(),
            "world_state": state.world_state.detach().cpu().clone(),
            "recurrent_state": state.recurrent_state.detach().cpu().clone(),
            "memory_keys": state.memory_keys.detach().cpu().clone(),
            "memory_values": state.memory_values.detach().cpu().clone(),
            "memory_valid": state.memory_valid.detach().cpu().clone(),
            "memory_cursor": state.memory_cursor.detach().cpu().clone()
        }

    def restore_subject_state(self, payload: dict[str, object], device=None) -> PACBrainState:
        if payload.get("state_schema_version") != 1:
            raise ValueError("unsupported subject-state schema")
        if payload.get("hidden_size") != self.config.hidden_size:
            raise ValueError("subject state hidden size does not match PACBrain")
        if payload.get("memory_slots") != self.config.memory_slots:
            raise ValueError("subject state memory capacity does not match PACBrain")
        target = torch.device(device) if device is not None else next(self.parameters()).device
        fields = ("self_state", "world_state", "recurrent_state", "memory_keys",
                  "memory_values", "memory_valid", "memory_cursor")
        tensors = {}
        for field in fields:
            value = payload.get(field)
            if not isinstance(value, Tensor):
                raise ValueError(f"subject state field {field} is missing or not a tensor")
            tensors[field] = value.detach().to(target).clone()
        state = PACBrainState(**tensors)
        batch = int(payload.get("batch_size", -1))
        if batch < 1:
            raise ValueError("subject state has invalid batch_size")
        self._validate_state(state, batch, state.self_state)
        return state

    @torch.no_grad()
    def predict_candidates(self, observation: Tensor, candidate_actions: Tensor,
                           state: PACBrainState | None = None) -> Tensor:
        if observation.ndim != 2 or candidate_actions.ndim != 3:
            raise ValueError("candidate prediction requires [B,O] and [B,K,A] tensors")
        batch, candidates, action_size = candidate_actions.shape
        if observation.shape != (batch, self.config.observation_size):
            raise ValueError("observation has an invalid shape")
        if action_size != self.config.action_size or candidates < 1:
            raise ValueError("candidate action shape does not match motor schema")
        base = state if state is not None else self.initial_state(
            batch, observation.device, observation.dtype
        )
        repeated = PACBrainState(
            base.self_state.repeat_interleave(candidates, dim=0),
            base.world_state.repeat_interleave(candidates, dim=0),
            base.recurrent_state.repeat_interleave(candidates, dim=0),
            base.memory_keys.repeat_interleave(candidates, dim=0),
            base.memory_values.repeat_interleave(candidates, dim=0),
            base.memory_valid.repeat_interleave(candidates, dim=0),
            base.memory_cursor.repeat_interleave(candidates, dim=0)
        )
        obs = observation.repeat_interleave(candidates, dim=0).unsqueeze(1)
        acts = candidate_actions.reshape(batch * candidates, 1, action_size)
        output = self.forward(obs, acts, repeated)
        return output.predicted_observations[:, 0].reshape(
            batch, candidates, self.config.observation_size
        )

    @torch.no_grad()
    def step(self, observation: Tensor, action: Tensor,
             state: PACBrainState | None = None) -> PACBrainOutput:
        if observation.ndim != 2 or action.ndim != 2:
            raise ValueError("step inputs must have shape [batch,features]")
        return self.forward(observation.unsqueeze(1), action.unsqueeze(1), state)

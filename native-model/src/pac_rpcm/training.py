from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .model import RPCMConfig, RecurrentPredictiveCore


def predictive_objective(
    prediction: Tensor,
    target: Tensor,
    log_variance: Tensor,
    attention: Tensor,
    attention_weight: float = 0.1,
) -> tuple[Tensor, dict[str, float]]:
    """Heteroscedastic next-observation loss plus a learned surprise estimate."""
    error = target - prediction
    gaussian_nll = 0.5 * (error.square() * torch.exp(-log_variance) + log_variance)
    prediction_loss = gaussian_nll.mean()
    surprise_target = error.detach().abs().mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
    attention_loss = F.smooth_l1_loss(attention, surprise_target)
    total = prediction_loss + attention_weight * attention_loss
    metrics = {
        "loss": float(total.detach().cpu()),
        "prediction_loss": float(prediction_loss.detach().cpu()),
        "attention_loss": float(attention_loss.detach().cpu()),
        "mse": float(error.detach().square().mean().cpu()),
    }
    return total, metrics


def make_smoke_sequences(
    batch: int = 64,
    steps: int = 16,
    observation_size: int = 16,
    action_size: int = 4,
    seed: int = 17,
) -> tuple[Tensor, Tensor]:
    """Generate toy dynamics for smoke tests only, never Minecraft knowledge."""
    if min(batch, steps, observation_size, action_size) < 1:
        raise ValueError("smoke dataset dimensions must be positive")
    generator = torch.Generator().manual_seed(seed)
    state_matrix = torch.randn(observation_size, observation_size, generator=generator) * 0.08
    state_matrix += torch.eye(observation_size) * 0.55
    action_matrix = torch.randn(action_size, observation_size, generator=generator) * 0.12
    observations = torch.zeros(batch, steps + 1, observation_size)
    actions = torch.rand(batch, steps, action_size, generator=generator) * 2.0 - 1.0
    observations[:, 0] = torch.rand(batch, observation_size, generator=generator) * 2.0 - 1.0
    for index in range(steps):
        observations[:, index + 1] = torch.tanh(
            observations[:, index] @ state_matrix + actions[:, index] @ action_matrix
        )
    return observations, actions


def train_smoke(steps: int = 160, seed: int = 17) -> tuple[RecurrentPredictiveCore, list[float]]:
    """Train a tiny instance on deterministic synthetic dynamics."""
    if steps < 1:
        raise ValueError("training steps must be positive")
    torch.manual_seed(seed)
    observations, actions = make_smoke_sequences(seed=seed)
    config = RPCMConfig(
        observation_size=observations.shape[-1],
        action_size=actions.shape[-1],
        hidden_size=48,
    )
    model = RecurrentPredictiveCore(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1.0e-5)
    losses: list[float] = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(observations[:, :-1], actions)
        loss, metrics = predictive_objective(
            output.predicted_observations,
            observations[:, 1:],
            output.predicted_log_variance,
            output.attention_salience,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(metrics["mse"])
    return model, losses


def load_trajectories(path: Path, device: torch.device) -> tuple[Tensor, Tensor]:
    """Load NPZ arrays: observations [N,T+1,O], actions [N,T,A]."""
    try:
        with np.load(path, allow_pickle=False) as data:
            observations = np.asarray(data["observations"], dtype=np.float32)
            actions = np.asarray(data["actions"], dtype=np.float32)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid PAC trajectory dataset: {path}") from exc

    if observations.ndim != 3 or actions.ndim != 3:
        raise ValueError("dataset arrays must have shapes [N,T+1,O] and [N,T,A]")
    if observations.shape[0] < 1 or observations.shape[1] < 2 or observations.shape[2] < 1:
        raise ValueError("dataset must contain at least one non-empty trajectory")
    if actions.shape[2] < 1 or observations.shape[0] != actions.shape[0]:
        raise ValueError("dataset sample/action dimensions do not align")
    if observations.shape[1] != actions.shape[1] + 1:
        raise ValueError("action/observation trajectory lengths do not align")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("dataset contains NaN or infinite values")
    if np.max(np.abs(observations)) > 1.0001 or np.max(np.abs(actions)) > 1.0001:
        raise ValueError("dataset features must be normalized to [-1,1]")

    return torch.from_numpy(observations).to(device), torch.from_numpy(actions).to(device)


def train_dataset(
    dataset_path: Path,
    output_path: Path,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    device_name: str = "auto",
) -> dict[str, float]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs/batch_size must be positive and learning_rate must be > 0")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")

    observations, actions = load_trajectories(dataset_path, device)
    config = RPCMConfig(
        observation_size=observations.shape[-1],
        action_size=actions.shape[-1],
        hidden_size=128,
    )
    model = RecurrentPredictiveCore(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-5)

    model.train()
    last_metrics: dict[str, float] = {}
    sample_count = observations.shape[0]
    for _ in range(epochs):
        permutation = torch.randperm(sample_count, device=device)
        for start in range(0, sample_count, batch_size):
            indices = permutation[start:start + batch_size]
            current = observations[indices, :-1]
            next_observations = observations[indices, 1:]
            current_actions = actions[indices]
            optimizer.zero_grad(set_to_none=True)
            output = model(current, current_actions)
            loss, last_metrics = predictive_objective(
                output.predicted_observations,
                next_observations,
                output.predicted_log_variance,
                output.attention_salience,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.__dict__, "state_dict": model.cpu().state_dict()}, output_path)
    return last_metrics


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the PAC-native recurrent predictive model from scratch"
    )
    parser.add_argument("--dataset", type=Path, required=True, help="NPZ with normalized observations/actions")
    parser.add_argument("--output", type=Path, default=Path("rpcm_checkpoint.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    metrics = train_dataset(
        args.dataset, args.output, args.epochs, args.batch_size, args.learning_rate, args.device
    )
    print(f"Saved scratch-trained RPCM checkpoint to {args.output}")
    print("Final training metrics:", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

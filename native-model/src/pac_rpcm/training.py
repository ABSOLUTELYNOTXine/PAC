from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .model import RPCMConfig, RecurrentPredictiveCore


DATASET_SCHEMA_VERSION = 2
CHECKPOINT_SCHEMA_VERSION = 2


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
    """Generate toy dynamics for unit tests only, never Minecraft knowledge."""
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
    """Load versioned NPZ data: observations [N,T+1,O], actions [N,T,A]."""
    try:
        with np.load(path, allow_pickle=False) as data:
            observations = np.asarray(data["observations"], dtype=np.float32)
            actions = np.asarray(data["actions"], dtype=np.float32)
            if "schema_version" not in data.files:
                raise ValueError("trajectory dataset is missing its schema_version")
            version = int(np.asarray(data["schema_version"]).reshape(-1)[0])
            if version != DATASET_SCHEMA_VERSION:
                raise ValueError(f"unsupported dataset schema version: {version}")
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid PAC trajectory dataset: {path}: {exc}") from exc

    if observations.ndim != 3 or actions.ndim != 3:
        raise ValueError("dataset arrays must have shapes [N,T+1,O] and [N,T,A]")
    if observations.shape[0] < 1 or observations.shape[1] < 3 or observations.shape[2] != 128:
        raise ValueError("schema v2 needs at least one episode with 128 features and two or more transitions")
    if actions.shape[2] != 12 or observations.shape[0] != actions.shape[0]:
        raise ValueError("dataset sample/action dimensions do not align")
    if observations.shape[1] != actions.shape[1] + 1:
        raise ValueError("action/observation trajectory lengths do not align")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("dataset contains NaN or infinite values")
    if np.max(np.abs(observations)) > 1.0001 or np.max(np.abs(actions)) > 1.0001:
        raise ValueError("dataset features must be normalized to [-1,1]")

    return torch.from_numpy(observations).to(device), torch.from_numpy(actions).to(device)


def _evaluate(
    model: RecurrentPredictiveCore,
    observations: Tensor,
    actions: Tensor,
    indices: Tensor,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "prediction_loss": 0.0, "attention_loss": 0.0, "mse": 0.0}
    seen = 0
    with torch.no_grad():
        for start in range(0, indices.numel(), batch_size):
            batch_indices = indices[start:start + batch_size]
            output = model(observations[batch_indices, :-1], actions[batch_indices])
            _, metrics = predictive_objective(
                output.predicted_observations,
                observations[batch_indices, 1:],
                output.predicted_log_variance,
                output.attention_salience,
            )
            count = int(batch_indices.numel())
            seen += count
            for key in totals:
                totals[key] += metrics[key] * count
    if seen == 0:
        raise ValueError("evaluation split is empty")
    return {key: value / seen for key, value in totals.items()}


def train_dataset(
    dataset_path: Path,
    output_path: Path,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    device_name: str = "auto",
    resume_path: Path | None = None,
    seed: int = 31,
) -> dict[str, float]:
    """Train on simulator/demo episodes and evaluate on held-out experience."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs/batch_size must be positive and learning_rate must be > 0")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")

    observations, actions = load_trajectories(dataset_path, device)
    sample_count = observations.shape[0]
    config = RPCMConfig(
        observation_size=observations.shape[-1],
        action_size=actions.shape[-1],
        hidden_size=128,
    )
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = RecurrentPredictiveCore(config).to(device)
    resume_checkpoint = None

    if resume_path is not None:
        try:
            checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"could not read resume checkpoint {resume_path}: {exc}") from exc
        stored_config = checkpoint.get("config", {})
        if stored_config != config.__dict__:
            raise ValueError("resume checkpoint model dimensions do not match this dataset")
        if checkpoint.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported resume checkpoint schema")
        if checkpoint.get("observation_schema_version") != DATASET_SCHEMA_VERSION:
            raise ValueError("resume checkpoint observation schema does not match this dataset")
        model.load_state_dict(checkpoint["state_dict"])
        resume_checkpoint = checkpoint

    split_generator = torch.Generator(device="cpu").manual_seed(seed)
    if sample_count >= 2:
        permutation = torch.randperm(sample_count, generator=split_generator).to(device)
        train_count = min(sample_count - 1, max(1, int(sample_count * 0.8)))
        train_observations = observations
        train_actions = actions
        evaluation_observations = observations
        evaluation_actions = actions
        train_indices = permutation[:train_count]
        evaluation_indices = permutation[train_count:]
        split_description = "held-out episodes"
    else:
        # A single human demonstration is split chronologically. This is weaker
        # than held-out episodes but permits a short first demo to be inspected.
        transition_count = actions.shape[1]
        split_point = min(transition_count - 1, max(1, int(transition_count * 0.8)))
        train_observations = observations[:, :split_point + 1]
        train_actions = actions[:, :split_point]
        evaluation_observations = observations[:, split_point:]
        evaluation_actions = actions[:, split_point:]
        train_indices = torch.zeros(1, dtype=torch.long, device=device)
        evaluation_indices = torch.zeros(1, dtype=torch.long, device=device)
        split_description = "chronological tail of one demonstration"

    initial_evaluation = _evaluate(
        model, evaluation_observations, evaluation_actions, evaluation_indices, batch_size
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-5)
    if resume_checkpoint is not None and "optimizer_state_dict" in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
    previous_training = (
        resume_checkpoint.get("training", {}) if resume_checkpoint is not None else {}
    )
    total_epochs = int(previous_training.get("total_epochs", previous_training.get("epochs_this_run", 0))) + epochs
    last_training_metrics: dict[str, float] = {}

    for epoch in range(epochs):
        model.train()
        epoch_generator = torch.Generator(device="cpu").manual_seed(seed + epoch + 1)
        shuffled = train_indices[
            torch.randperm(train_indices.numel(), generator=epoch_generator).to(device)
        ]
        for start in range(0, shuffled.numel(), batch_size):
            batch_indices = shuffled[start:start + batch_size]
            output = model(
                train_observations[batch_indices, :-1],
                train_actions[batch_indices],
            )
            loss, last_training_metrics = predictive_objective(
                output.predicted_observations,
                train_observations[batch_indices, 1:],
                output.predicted_log_variance,
                output.attention_salience,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    final_evaluation = _evaluate(
        model, evaluation_observations, evaluation_actions, evaluation_indices, batch_size
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu()
    checkpoint_payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "observation_schema_version": DATASET_SCHEMA_VERSION,
        "config": config.__dict__,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training": {
            "epochs_this_run": epochs,
            "total_epochs": total_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "episodes": sample_count,
            "steps_per_episode": int(actions.shape[1]),
            "split": split_description,
            "training_metrics": last_training_metrics,
        },
        "evaluation": {
            "initial": initial_evaluation,
            "final": final_evaluation,
        },
    }
    torch.save(checkpoint_payload, output_path)

    result = {
        "initial_eval_mse": initial_evaluation["mse"],
        "final_eval_mse": final_evaluation["mse"],
        "final_eval_loss": final_evaluation["loss"],
        "training_mse": last_training_metrics.get("mse", float("nan")),
        "episodes": float(sample_count),
        "steps_per_episode": float(actions.shape[1]),
    }
    print("Evaluation split:", split_description)
    print("Evaluation before training:", initial_evaluation)
    print("Evaluation after training:", final_evaluation)
    print("Saved checkpoint:", output_path)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the PAC-native recurrent predictive model from scratch or resume a checkpoint"
    )
    parser.add_argument("--dataset", type=Path, required=True, help="NPZ with normalized observations/actions")
    parser.add_argument("--output", type=Path, default=Path("rpcm_checkpoint.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path, default=None, help="optional previous PAC RPCM checkpoint")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args(argv)
    metrics = train_dataset(
        args.dataset,
        args.output,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.device,
        args.resume,
        args.seed,
    )
    print("Training summary:", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

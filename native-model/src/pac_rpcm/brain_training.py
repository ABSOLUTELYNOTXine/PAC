from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from .brain import PACBrain, PACBrainConfig

DATASET_SCHEMA_VERSION = 1
BRAIN_CHECKPOINT_VERSION = 2


def _modality_error(error: Tensor) -> Tensor:
    groups = (error[..., 0:17], error[..., 17:107], error[..., 107:117], error[..., 117:128])
    return torch.stack([part.detach().abs().mean(dim=-1) for part in groups], dim=-1)


def cognitive_objective(output, target: Tensor) -> tuple[Tensor, dict[str, float]]:
    error = target - output.predicted_observations
    gaussian_nll = 0.5 * (error.square() * torch.exp(-output.predicted_log_variance)
                          + output.predicted_log_variance)
    prediction_loss = gaussian_nll.mean()
    mse = error.detach().square().mean()
    surprise_target = error.detach().abs().mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
    salience_loss = F.smooth_l1_loss(output.attention_salience, surprise_target)
    modality_target = torch.softmax(_modality_error(error) / 0.05, dim=-1)
    modality_prediction = output.modality_surprise.clamp_min(1.0e-7)
    modality_loss = F.kl_div(modality_prediction.log(), modality_target, reduction="none").sum(dim=-1).mean()
    workspace_prediction = output.workspace_weights.clamp_min(1.0e-7)
    workspace_loss = F.kl_div(workspace_prediction.log(), modality_target, reduction="none").sum(dim=-1).mean()
    total = prediction_loss + 0.10 * salience_loss + 0.05 * modality_loss + 0.05 * workspace_loss
    metrics = {
        "loss": float(total.detach().cpu()), "prediction_loss": float(prediction_loss.detach().cpu()),
        "salience_loss": float(salience_loss.detach().cpu()), "modality_loss": float(modality_loss.detach().cpu()),
        "workspace_loss": float(workspace_loss.detach().cpu()), "mse": float(mse.cpu())
    }
    return total, metrics


def load_trajectories(path: Path, device: torch.device) -> tuple[Tensor, Tensor]:
    try:
        with np.load(path, allow_pickle=False) as data:
            observations = np.asarray(data["observations"], dtype=np.float32)
            actions = np.asarray(data["actions"], dtype=np.float32)
            if "schema_version" not in data.files:
                raise ValueError("dataset is missing schema_version")
            version = int(np.asarray(data["schema_version"]).reshape(-1)[0])
            if version != DATASET_SCHEMA_VERSION:
                raise ValueError(f"unsupported dataset schema: {version}")
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid PAC experience dataset {path}: {exc}") from exc
    if observations.ndim != 3 or actions.ndim != 3:
        raise ValueError("observations/actions must be rank-3 arrays")
    if observations.shape[0] < 1 or observations.shape[1] < 3 or observations.shape[2] != 128:
        raise ValueError("schema v1 requires episodes with two transitions and 128 observation features")
    if actions.shape[0] != observations.shape[0] or actions.shape[2] != 12:
        raise ValueError("schema v1 actions must align with episodes and have 12 features")
    if observations.shape[1] != actions.shape[1] + 1:
        raise ValueError("each action must connect one observation to the next")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("dataset contains NaN or infinite values")
    if np.max(np.abs(observations)) > 1.0001 or np.max(np.abs(actions)) > 1.0001:
        raise ValueError("schema v1 features must be normalized to [-1,1]")
    return torch.from_numpy(observations).to(device), torch.from_numpy(actions).to(device)


def _load_layout_families(path: Path, episode_count: int) -> set[str] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            if "layout_families" not in data.files:
                return None
            families = np.asarray(data["layout_families"]).astype(str)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read layout metadata from {path}: {exc}") from exc
    if families.shape != (episode_count,) or np.any(families == ""):
        raise ValueError(f"dataset {path} has invalid layout_families metadata")
    return set(families.tolist())


def _evaluate(model: PACBrain, observations: Tensor, actions: Tensor,
              indices: Tensor, batch_size: int) -> dict[str, float]:
    model.eval()
    totals = {k: 0.0 for k in ("loss", "prediction_loss", "salience_loss",
                               "modality_loss", "workspace_loss", "mse")}
    baseline, seen = 0.0, 0
    with torch.no_grad():
        for start in range(0, indices.numel(), batch_size):
            ids = indices[start:start + batch_size]
            current, target = observations[ids, :-1], observations[ids, 1:]
            output = model(current, actions[ids])
            _, metrics = cognitive_objective(output, target)
            count = int(ids.numel())
            seen += count
            for key in totals:
                totals[key] += metrics[key] * count
            baseline += float((target - current).square().mean().cpu()) * count
    if seen == 0:
        raise ValueError("evaluation split is empty")
    result = {k: v / seen for k, v in totals.items()}
    result["persistence_baseline_mse"] = baseline / seen
    return result


def train_brain_dataset(
    dataset_path: Path, output_path: Path, epochs: int = 6, batch_size: int = 6,
    learning_rate: float = 0.0007, device_name: str = "auto",
    resume_path: Path | None = None, seed: int = 41,
    hidden_size: int = 128, memory_slots: int = 32,
    evaluation_dataset_path: Path | None = None,
) -> dict[str, float]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs/batch_size must be positive and learning_rate > 0")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available()
                          else "cpu" if device_name == "auto" else device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    observations, actions = load_trajectories(dataset_path, device)
    episode_count = observations.shape[0]
    training_layouts = _load_layout_families(dataset_path, episode_count)
    ood_observations = ood_actions = ood_indices = None
    ood_layouts = None
    if evaluation_dataset_path is not None:
        ood_observations, ood_actions = load_trajectories(evaluation_dataset_path, device)
        ood_episode_count = ood_observations.shape[0]
        ood_layouts = _load_layout_families(evaluation_dataset_path, ood_episode_count)
        if training_layouts is not None:
            if ood_layouts is None:
                raise ValueError("OOD evaluation dataset must declare layout_families when training data does")
            overlap = training_layouts.intersection(ood_layouts)
            if overlap:
                raise ValueError(f"OOD layout families overlap training data: {sorted(overlap)}")
        ood_indices = torch.arange(ood_episode_count, device=device, dtype=torch.long)
    config = PACBrainConfig(hidden_size=hidden_size, memory_slots=memory_slots)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = PACBrain(config).to(device)
    previous = None
    if resume_path is not None:
        try:
            checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"could not load PACBrain checkpoint {resume_path}: {exc}") from exc
        if checkpoint.get("brain_checkpoint_version") != BRAIN_CHECKPOINT_VERSION:
            raise ValueError("resume file is not a compatible PACBrain checkpoint")
        if checkpoint.get("observation_schema_version") != DATASET_SCHEMA_VERSION:
            raise ValueError("checkpoint sensory schema does not match dataset")
        if checkpoint.get("config") != config.__dict__:
            raise ValueError("checkpoint model dimensions do not match requested PACBrain config")
        model.load_state_dict(checkpoint["state_dict"])
        previous = checkpoint

    split_gen = torch.Generator(device="cpu").manual_seed(seed)
    if episode_count >= 2:
        permutation = torch.randperm(episode_count, generator=split_gen).to(device)
        train_count = min(episode_count - 1, max(1, int(episode_count * 0.8)))
        train_observations, train_actions = observations, actions
        eval_observations, eval_actions = observations, actions
        train_indices, eval_indices = permutation[:train_count], permutation[train_count:]
        split_description = "held-out episodes"
    else:
        transition_count = actions.shape[1]
        split_point = min(transition_count - 1, max(1, int(transition_count * 0.8)))
        train_observations = observations[:, :split_point + 1]
        train_actions = actions[:, :split_point]
        eval_observations, eval_actions = observations[:, split_point:], actions[:, split_point:]
        train_indices = torch.zeros(1, dtype=torch.long, device=device)
        eval_indices = torch.zeros(1, dtype=torch.long, device=device)
        split_description = "chronological tail of one demonstration"

    initial_eval = _evaluate(model, eval_observations, eval_actions, eval_indices, batch_size)
    initial_ood = (
        _evaluate(model, ood_observations, ood_actions, ood_indices, batch_size)
        if ood_observations is not None else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2.0e-5)
    if previous is not None:
        optimizer.load_state_dict(previous["optimizer_state_dict"])
    total_epochs = int(previous.get("training", {}).get("total_epochs", 0) if previous else 0) + epochs
    last_metrics = {}
    for epoch in range(epochs):
        model.train()
        gen = torch.Generator(device="cpu").manual_seed(seed + epoch + 1)
        shuffled = train_indices[torch.randperm(train_indices.numel(), generator=gen).to(device)]
        for start in range(0, shuffled.numel(), batch_size):
            ids = shuffled[start:start + batch_size]
            output = model(train_observations[ids, :-1], train_actions[ids])
            loss, last_metrics = cognitive_objective(output, train_observations[ids, 1:])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    final_eval = _evaluate(model, eval_observations, eval_actions, eval_indices, batch_size)
    final_ood = (
        _evaluate(model, ood_observations, ood_actions, ood_indices, batch_size)
        if ood_observations is not None else None
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "brain_checkpoint_version": BRAIN_CHECKPOINT_VERSION,
        "observation_schema_version": DATASET_SCHEMA_VERSION,
        "model_family": "PACBrain", "config": config.__dict__,
        "state_dict": model.cpu().state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "training": {
            "epochs_this_run": epochs, "total_epochs": total_epochs, "batch_size": batch_size,
            "learning_rate": learning_rate, "seed": seed, "episodes": episode_count,
            "steps_per_episode": int(actions.shape[1]), "split": split_description,
            "last_training_metrics": last_metrics
        },
        "evaluation": {
            "initial": initial_eval,
            "final": final_eval,
            "out_of_distribution": (
                {
                    "initial": initial_ood,
                    "final": final_ood,
                    "layout_families": sorted(ood_layouts) if ood_layouts is not None else None,
                    "training_layout_families": sorted(training_layouts) if training_layouts is not None else None,
                } if final_ood is not None else None
            ),
        }
    }
    torch.save(payload, output_path)
    print("Evaluation split:", split_description)
    print("Before training:", initial_eval)
    print("After training:", final_eval)
    if final_ood is not None:
        print("OOD evaluation before training:", initial_ood)
        print("OOD evaluation after training:", final_ood)
        print("OOD layout families:", sorted(ood_layouts) if ood_layouts is not None else "not declared")
    print("Saved PACBrain checkpoint:", output_path)
    result = {
        "initial_eval_mse": initial_eval["mse"], "final_eval_mse": final_eval["mse"],
        "persistence_baseline_mse": final_eval["persistence_baseline_mse"],
        "training_mse": last_metrics.get("mse", float("nan")),
        "episodes": float(episode_count), "steps_per_episode": float(actions.shape[1])
    }
    if final_ood is not None:
        result["ood_initial_mse"] = initial_ood["mse"]
        result["ood_final_mse"] = final_ood["mse"]
        result["ood_persistence_baseline_mse"] = final_ood["persistence_baseline_mse"]
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train PACBrain on perspective-limited PAC Lab episodes")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pac_brain_checkpoint.pt"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.0007)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--memory-slots", type=int, default=32)
    parser.add_argument("--evaluation-dataset", type=Path, default=None,
                        help="Optional dataset from disjoint map families for out-of-distribution evaluation")
    args = parser.parse_args(argv)
    train_brain_dataset(args.dataset, args.output, args.epochs, args.batch_size, args.learning_rate,
                        args.device, args.resume, args.seed, args.hidden_size, args.memory_slots,
                        args.evaluation_dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .model import RPCMConfig, RecurrentPredictiveCore
from .sandbox import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    SCHEMA_VERSION,
    VoxelSandbox,
)


def command_to_action(command: str) -> tuple[np.ndarray, int]:
    """Translate a human demonstration command into motor controls and repeat count."""
    parts = command.strip().lower().split()
    action = np.zeros(ACTION_SIZE, dtype=np.float32)
    if not parts:
        raise ValueError("empty command")
    name = parts[0]
    repeat = 1
    if len(parts) > 1:
        try:
            repeat = int(parts[1])
        except ValueError as exc:
            raise ValueError("repeat count must be an integer") from exc
    if repeat < 1 or repeat > 100:
        raise ValueError("repeat count must be between 1 and 100")

    mapping = {
        "forward": (0, 1.0),
        "back": (0, -1.0),
        "left": (1, -1.0),
        "right": (1, 1.0),
        "turn-left": (2, -1.0),
        "turn-right": (2, 1.0),
        "look-down": (3, -1.0),
        "look-up": (3, 1.0),
        "jump": (4, 1.0),
        "mine": (5, 1.0),
        "place": (6, 1.0),
        "use": (7, 1.0),
        "sprint": (11, 1.0),
    }
    if name in mapping:
        index, value = mapping[name]
        action[index] = value
    elif name in ("stone", "wood", "sand"):
        action[8 + ("stone", "wood", "sand").index(name)] = 1.0
    elif name == "wait":
        pass
    else:
        raise ValueError(f"unknown PAC Lab command: {name}")
    return action, repeat


def load_checkpoint(path: Path) -> tuple[RecurrentPredictiveCore, torch.device]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("checkpoint_schema_version") != 2:
            raise ValueError("unsupported RPCM checkpoint schema")
        if payload.get("observation_schema_version") != SCHEMA_VERSION:
            raise ValueError("RPCM checkpoint observation schema does not match PAC Lab")
        config = RPCMConfig(**payload["config"])
        model = RecurrentPredictiveCore(config)
        model.load_state_dict(payload["state_dict"])
    except (OSError, RuntimeError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot load PAC RPCM checkpoint {path}: {exc}") from exc
    model.eval()
    return model, torch.device("cpu")


def describe_observation(observation: np.ndarray) -> str:
    x = (observation[0] + 1.0) * 0.5
    y = (observation[1] + 1.0) * 0.5
    z = (observation[2] + 1.0) * 0.5
    visible_names = ("none", "stone", "wood", "sand", "ore")
    ray_start = 17 + (1 * 5 + 2) * 6
    ray_class = int(np.argmax(observation[ray_start:ray_start + 5]))
    central_visual = visible_names[ray_class]
    aim = "none"
    if observation[107] > 0.5:
        aim = f"hit at {observation[108] * 4.5:.2f} blocks"
    inventory = ",".join(str(int(round(value * 64))) for value in observation[13:16])
    return (
        f"body=({x:.2f},{y:.2f},{z:.2f}) "
        f"centre-ray={central_visual} reticle={aim} inventory[stone,wood,sand]=[{inventory}]"
    )


def run_lab(seed: int, checkpoint_path: Path | None, output_path: Path) -> int:
    world = VoxelSandbox(seed=seed)
    observation = world.observe()
    model = None
    hidden_state = None
    if checkpoint_path is not None:
        model, _ = load_checkpoint(checkpoint_path)
        hidden_state = torch.zeros(1, model.config.hidden_size)

    observations = [observation.copy()]
    actions: list[np.ndarray] = []
    print("PAC Lab — structured sensorimotor demonstration environment")
    print("Commands: forward/back/left/right, turn-left/right, look-up/down, jump, mine, place, use, sprint, stone/wood/sand, wait")
    print("Append a repeat count, for example: mine 8. Type status or quit.")
    print("A blank model means record-only mode; a checkpoint enables prediction diagnostics.")
    print(describe_observation(observation))

    while True:
        try:
            raw = input("PAC Lab> ").strip()
        except EOFError:
            break
        if raw.lower() in ("quit", "exit"):
            break
        if raw.lower() == "status":
            print(describe_observation(observation))
            continue

        try:
            action, repeat = command_to_action(raw)
        except ValueError as exc:
            print(f"Command error: {exc}")
            continue

        for _ in range(repeat):
            if model is not None:
                obs_tensor = torch.from_numpy(observation).unsqueeze(0)
                action_tensor = torch.from_numpy(action).unsqueeze(0)
                with torch.no_grad():
                    prediction = model.step(obs_tensor, action_tensor, hidden_state)
                predicted = prediction.predicted_observations[0, 0].cpu().numpy()
                hidden_state = prediction.final_state.detach()
            next_observation = world.step(action)
            actions.append(action.copy())
            observations.append(next_observation.copy())

            if model is not None:
                error = float(np.mean((predicted - next_observation) ** 2))
                salience = float(prediction.attention_salience[0, 0, 0].cpu())
                print(f"prediction_mse={error:.5f} predicted_surprise={salience:.3f}")

            observation = next_observation
        print(describe_observation(observation))

    if actions:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            observations=np.asarray(observations, dtype=np.float32)[None, ...],
            actions=np.asarray(actions, dtype=np.float32)[None, ...],
            schema_version=np.array([SCHEMA_VERSION], dtype=np.int32),
        )
        print(f"Recorded {len(actions)} transitions to {output_path}")
    else:
        print("No transitions recorded.")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interact with PAC through a structured voxel-world demonstration")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("datasets/human_demo.npz"))
    args = parser.parse_args(argv)
    return run_lab(args.seed, args.checkpoint, args.output)


if __name__ == "__main__":
    raise SystemExit(main())

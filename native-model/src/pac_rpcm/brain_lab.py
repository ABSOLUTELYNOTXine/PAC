from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
from .brain import PACBrain, PACBrainConfig
from .lab import command_to_action, describe_observation
from .sandbox import ACTION_SIZE, SCHEMA_VERSION, VoxelSandbox


def load_brain(path: Path) -> tuple[PACBrain, dict]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("model_family") != "PACBrain" or payload.get("brain_checkpoint_version") != 2:
            raise ValueError("file is not a compatible PACBrain checkpoint")
        if payload.get("observation_schema_version") != SCHEMA_VERSION:
            raise ValueError("checkpoint observation schema does not match PAC Lab")
        model = PACBrain(PACBrainConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
    except (OSError, RuntimeError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot load PACBrain checkpoint {path}: {exc}") from exc
    model.eval()
    return model, payload


def run_lab(seed: int, checkpoint_path: Path, output_path: Path) -> int:
    model, checkpoint = load_brain(checkpoint_path)
    world = VoxelSandbox(seed=seed)
    observation = world.observe()
    state = model.initial_state(1, device="cpu")
    observations, actions = [observation.copy()], []
    candidates = torch.zeros(1, 4, ACTION_SIZE)
    candidates[0, 1, 0] = 1.0
    candidates[0, 2, 2] = -1.0
    candidates[0, 3, 5] = 1.0
    names = ("wait", "forward", "turn-left", "mine")

    print("PAC Brain Lab — structured sensorimotor demonstration")
    print("Commands: forward/back/left/right, turn-left/right, look-up/down, jump, mine, place, use, sprint, stone/wood/sand, wait")
    print("Append a repeat count, e.g. mine 8. Type status or quit.")
    print("This interface inspects predictions and memory; it is not natural-language dialogue.")
    print("Checkpoint metadata:", checkpoint.get("training", {}))
    print(describe_observation(observation))

    while True:
        try:
            raw = input("PAC Brain Lab> ").strip()
        except EOFError:
            break
        if raw.lower() in ("quit", "exit"):
            break
        if raw.lower() == "status":
            print(describe_observation(observation), "memory slots:", int(state.memory_valid.sum().item()))
            continue
        try:
            action, repeat = command_to_action(raw)
        except ValueError as exc:
            print("Command error:", exc)
            continue

        for _ in range(repeat):
            obs_tensor = torch.from_numpy(observation).unsqueeze(0)
            action_tensor = torch.from_numpy(action).unsqueeze(0)
            with torch.no_grad():
                alternatives = model.predict_candidates(obs_tensor, candidates, state)
                output = model.step(obs_tensor, action_tensor, state)
            predicted = output.predicted_observations[0, 0].cpu().numpy()
            state = output.final_state
            actual = world.step(action)
            error = float(np.mean((predicted - actual) ** 2))
            weights = output.workspace_weights[0, 0].cpu().tolist()
            salience = float(output.attention_salience[0, 0, 0].cpu())
            recalled = float(output.recalled_memory[0, 0].norm().cpu())
            print(f"prediction_mse={error:.5f} salience={salience:.3f} recalled_memory_norm={recalled:.3f}")
            print("workspace[self,vision,reticle,feedback]=" + ",".join(f"{v:.2f}" for v in weights))
            for index, name in enumerate(names):
                px = float(alternatives[0, index, 0].cpu())
                pz = float(alternatives[0, index, 2].cpu())
                print(f"  imagined {name}: normalized X/Z=({px:+.3f},{pz:+.3f})")
            actions.append(action.copy())
            observations.append(actual.copy())
            observation = actual
        print(describe_observation(observation))

    if actions:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, observations=np.asarray(observations, dtype=np.float32)[None, ...],
                            actions=np.asarray(actions, dtype=np.float32)[None, ...],
                            schema_version=np.array([SCHEMA_VERSION], dtype=np.int32))
        print(f"Recorded {len(actions)} transitions to {output_path}")
    else:
        print("No transitions recorded.")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interact with PACBrain through PAC Lab")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("datasets/brain_demo.npz"))
    args = parser.parse_args(argv)
    return run_lab(args.seed, args.checkpoint, args.output)


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import Tensor, nn

from .brain import PACBrain, PACBrainConfig, PACBrainState
from .brain_training import BRAIN_CHECKPOINT_VERSION, DATASET_SCHEMA_VERSION


INPUT_NAMES = (
    "observation",
    "action",
    "self_state",
    "world_state",
    "recurrent_state",
    "memory_keys",
    "memory_values",
    "memory_valid",
    "memory_cursor",
)
OUTPUT_NAMES = (
    "predicted_observation",
    "predicted_log_variance",
    "attention_salience",
    "workspace_weights",
    "modality_surprise",
    "next_self_state",
    "next_world_state",
    "next_recurrent_state",
    "next_memory_keys",
    "next_memory_values",
    "next_memory_valid",
    "next_memory_cursor",
)


class PACBrainStepExport(nn.Module):
    """Flat tensor interface for one stateful PACBrain inference step."""

    def __init__(self, brain: PACBrain) -> None:
        super().__init__()
        self.brain = brain

    def forward(
        self,
        observation: Tensor,
        action: Tensor,
        self_state: Tensor,
        world_state: Tensor,
        recurrent_state: Tensor,
        memory_keys: Tensor,
        memory_values: Tensor,
        memory_valid: Tensor,
        memory_cursor: Tensor,
    ) -> tuple[Tensor, ...]:
        state = PACBrainState(
            self_state,
            world_state,
            recurrent_state,
            memory_keys,
            memory_values,
            memory_valid,
            memory_cursor,
        )
        output = self.brain.step(observation, action, state)
        next_state = output.final_state
        return (
            output.predicted_observations[:, 0],
            output.predicted_log_variance[:, 0],
            output.attention_salience[:, 0],
            output.workspace_weights[:, 0],
            output.modality_surprise[:, 0],
            next_state.self_state,
            next_state.world_state,
            next_state.recurrent_state,
            next_state.memory_keys,
            next_state.memory_values,
            next_state.memory_valid,
            next_state.memory_cursor,
        )


def _load_checkpoint(path: Path) -> tuple[PACBrain, dict[str, object]]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"could not load PACBrain checkpoint {path}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("model_family") != "PACBrain":
        raise ValueError("file is not a PACBrain checkpoint")
    if payload.get("brain_checkpoint_version") != BRAIN_CHECKPOINT_VERSION:
        raise ValueError("unsupported PACBrain checkpoint version")
    if payload.get("observation_schema_version") != DATASET_SCHEMA_VERSION:
        raise ValueError("checkpoint sensory schema does not match PAC Lab schema v2")

    try:
        config = PACBrainConfig(**payload["config"])
        brain = PACBrain(config)
        brain.load_state_dict(payload["state_dict"], strict=True)
    except (KeyError, TypeError, RuntimeError, ValueError) as exc:
        raise ValueError(f"checkpoint architecture is incomplete or incompatible: {exc}") from exc
    brain.eval()
    return brain, payload


def _example_inputs(brain: PACBrain) -> tuple[Tensor, ...]:
    state = brain.initial_state(1, device="cpu")
    return (
        torch.zeros(1, brain.config.observation_size, dtype=torch.float32),
        torch.zeros(1, brain.config.action_size, dtype=torch.float32),
        state.self_state,
        state.world_state,
        state.recurrent_state,
        state.memory_keys,
        state.memory_values,
        state.memory_valid,
        state.memory_cursor,
    )


def _manifest(checkpoint: dict[str, object], brain: PACBrain) -> dict[str, object]:
    config = brain.config.__dict__
    hidden = brain.config.hidden_size
    slots = brain.config.memory_slots
    return {
        "format": "ONNX",
        "format_version": 1,
        "model_family": "PACBrain",
        "brain_checkpoint_version": BRAIN_CHECKPOINT_VERSION,
        "observation_schema_version": DATASET_SCHEMA_VERSION,
        "observation_size": brain.config.observation_size,
        "action_size": brain.config.action_size,
        "batch_size": 1,
        "config": config,
        "inputs": [
            {"name": "observation", "dtype": "float32", "shape": [1, 128]},
            {"name": "action", "dtype": "float32", "shape": [1, 12]},
            {"name": "self_state", "dtype": "float32", "shape": [1, hidden]},
            {"name": "world_state", "dtype": "float32", "shape": [1, hidden]},
            {"name": "recurrent_state", "dtype": "float32", "shape": [1, hidden]},
            {"name": "memory_keys", "dtype": "float32", "shape": [1, slots, hidden]},
            {"name": "memory_values", "dtype": "float32", "shape": [1, slots, hidden]},
            {"name": "memory_valid", "dtype": "bool", "shape": [1, slots]},
            {"name": "memory_cursor", "dtype": "int64", "shape": [1]},
        ],
        "outputs": list(OUTPUT_NAMES),
        "output_specs": [
            {"name": "predicted_observation", "dtype": "float32", "shape": [1, 128]},
            {"name": "predicted_log_variance", "dtype": "float32", "shape": [1, 1]},
            {"name": "attention_salience", "dtype": "float32", "shape": [1, 1]},
            {"name": "workspace_weights", "dtype": "float32", "shape": [1, 4]},
            {"name": "modality_surprise", "dtype": "float32", "shape": [1, 4]},
            {"name": "next_self_state", "dtype": "float32", "shape": [1, hidden]},
            {"name": "next_world_state", "dtype": "float32", "shape": [1, hidden]},
            {"name": "next_recurrent_state", "dtype": "float32", "shape": [1, hidden]},
            {"name": "next_memory_keys", "dtype": "float32", "shape": [1, slots, hidden]},
            {"name": "next_memory_values", "dtype": "float32", "shape": [1, slots, hidden]},
            {"name": "next_memory_valid", "dtype": "bool", "shape": [1, slots]},
            {"name": "next_memory_cursor", "dtype": "int64", "shape": [1]},
        ],
        "state_fields": [
            "self_state",
            "world_state",
            "recurrent_state",
            "memory_keys",
            "memory_values",
            "memory_valid",
            "memory_cursor",
        ],
        "training": checkpoint.get("training", {}),
        "evaluation": checkpoint.get("evaluation", {}),
        "runtime_note": (
            "The model is trained on PAC Lab schema v2. It cannot drive live Minecraft "
            "decisions until Forge emits the same validated 128/12 sensory-action contract."
        ),
    }


def export_brain_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    manifest_path: Path | None = None,
) -> dict[str, object]:
    brain, checkpoint = _load_checkpoint(checkpoint_path)
    wrapper = PACBrainStepExport(brain).eval()
    example_inputs = _example_inputs(brain)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        example_inputs,
        str(output_path),
        input_names=list(INPUT_NAMES),
        output_names=list(OUTPUT_NAMES),
        opset_version=18,
        dynamo=True,
        external_data=False,
        optimize=True,
    )

    graph = onnx.load(str(output_path))
    contract_metadata = {
        "pac.model_family": "PACBrain",
        "pac.inference_contract_version": "1",
        "pac.observation_schema_version": str(DATASET_SCHEMA_VERSION),
        "pac.observation_size": str(brain.config.observation_size),
        "pac.action_size": str(brain.config.action_size),
        "pac.hidden_size": str(brain.config.hidden_size),
        "pac.memory_slots": str(brain.config.memory_slots),
    }
    existing_metadata = {item.key: item for item in graph.metadata_props}
    for key, value in contract_metadata.items():
        if key in existing_metadata:
            existing_metadata[key].value = value
        else:
            item = graph.metadata_props.add()
            item.key = key
            item.value = value
    onnx.save(graph, str(output_path))
    onnx.checker.check_model(graph)
    _verify_runtime_parity(wrapper, example_inputs, output_path)

    manifest = _manifest(checkpoint, brain)
    target_manifest = manifest_path or output_path.with_suffix(".json")
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "model_path": str(output_path),
        "manifest_path": str(target_manifest),
        "input_count": len(INPUT_NAMES),
        "output_count": len(OUTPUT_NAMES),
        "hidden_size": brain.config.hidden_size,
        "memory_slots": brain.config.memory_slots,
        "schema_version": DATASET_SCHEMA_VERSION,
    }


def _verify_runtime_parity(
    wrapper: PACBrainStepExport,
    example_inputs: tuple[Tensor, ...],
    model_path: Path,
) -> None:
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    state = wrapper.brain.initial_state(1, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(731)
    for step_index in range(4):
        observation = torch.rand(
            (1, wrapper.brain.config.observation_size), generator=generator
        ) * 2.0 - 1.0
        action = torch.rand(
            (1, wrapper.brain.config.action_size), generator=generator
        ) * 2.0 - 1.0
        step_inputs = (
            observation,
            action,
            state.self_state,
            state.world_state,
            state.recurrent_state,
            state.memory_keys,
            state.memory_values,
            state.memory_valid,
            state.memory_cursor,
        )
        feed = {
            name: tensor.detach().cpu().numpy()
            for name, tensor in zip(INPUT_NAMES, step_inputs)
        }
        with torch.no_grad():
            expected = wrapper(*step_inputs)
        actual = session.run(list(OUTPUT_NAMES), feed)

        if len(actual) != len(expected):
            raise RuntimeError("ONNX runtime returned an unexpected output count")
        for name, reference, candidate in zip(OUTPUT_NAMES, expected, actual):
            reference_array = reference.detach().cpu().numpy()
            if reference_array.shape != candidate.shape:
                raise RuntimeError(
                    f"ONNX output {name} has shape {candidate.shape}; "
                    f"expected {reference_array.shape}"
                )
            if reference_array.dtype == np.bool_ or reference_array.dtype == np.int64:
                matches = np.array_equal(reference_array, candidate)
            else:
                matches = np.allclose(reference_array, candidate, rtol=1.0e-4, atol=1.0e-5)
            if not matches:
                difference = float(np.max(np.abs(reference_array.astype(np.float64)
                                                 - candidate.astype(np.float64))))
                raise RuntimeError(
                    f"ONNX output {name} does not match PyTorch; max absolute error={difference}"
                )
        state = type(state)(*(torch.from_numpy(value.copy()) for value in actual[5:12]))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export and validate a stateful PACBrain ONNX inference step"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/pac_brain_step.onnx")
    )
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    result = export_brain_checkpoint(args.checkpoint, args.output, args.manifest)
    print("Exported and verified PACBrain ONNX step:", json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

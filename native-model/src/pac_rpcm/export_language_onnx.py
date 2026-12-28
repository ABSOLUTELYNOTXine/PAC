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

from .language import PACLanguageConfig, PACLanguageModel, BOS_TOKEN, LANGUAGE_SCHEMA_VERSION
from .language_training import LANGUAGE_CHECKPOINT_VERSION, MODEL_FAMILY


class PACLanguageStepExport(nn.Module):
    """Single autoregressive step with explicit recurrent state."""

    def __init__(self, model: PACLanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, token_ids: Tensor, initial_state: Tensor) -> tuple[Tensor, Tensor]:
        output = self.model(token_ids, initial_state)
        return output.logits[:, -1, :], output.next_state


def export_language_checkpoint(
    checkpoint_path: Path, output_path: Path, manifest_path: Path | None = None
) -> dict[str, object]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload.get("model_family") != MODEL_FAMILY:
        raise ValueError("file is not a PACLanguageModel checkpoint")
    if payload.get("language_checkpoint_version") != LANGUAGE_CHECKPOINT_VERSION:
        raise ValueError("unsupported PAC language checkpoint version")
    if payload.get("language_schema_version") != LANGUAGE_SCHEMA_VERSION:
        raise ValueError("PAC language tokenizer/schema version mismatch")
    config = PACLanguageConfig(**payload["config"])
    model = PACLanguageModel(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    wrapper = PACLanguageStepExport(model).eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    example_tokens = torch.tensor([[BOS_TOKEN, 80, 65, 67]], dtype=torch.long)
    example_state = model.initial_state(1, device="cpu")
    torch.onnx.export(
        wrapper,
        (example_tokens, example_state),
        str(output_path),
        input_names=["token_ids", "initial_state"],
        output_names=["next_logits", "next_state"],
        dynamic_axes={"token_ids": {1: "sequence_length"}},
        opset_version=17,
        dynamo=False,
        external_data=False,
    )
    graph = onnx.load(str(output_path))
    metadata = {
        "pac.model_family": MODEL_FAMILY,
        "pac.language_schema_version": str(LANGUAGE_SCHEMA_VERSION),
        "pac.vocab_size": str(config.vocab_size),
        "pac.hidden_size": str(config.hidden_size),
        "pac.layers": str(config.layers),
        "pac.tokenizer": "utf8-byte-v1",
        "pac.pretrained_weights": "false",
    }
    existing = {item.key: item for item in graph.metadata_props}
    for key, value in metadata.items():
        item = existing.get(key)
        if item is None:
            item = graph.metadata_props.add()
            item.key = key
        item.value = value
    onnx.save(graph, str(output_path))
    onnx.checker.check_model(graph)
    _verify_runtime_parity(wrapper, model, output_path)

    manifest = {
        "format": "ONNX",
        "format_version": 1,
        "model_family": MODEL_FAMILY,
        "language_schema_version": LANGUAGE_SCHEMA_VERSION,
        "tokenizer": "PAC UTF-8 byte vocabulary v1",
        "pretrained_weights": False,
        "initialization": "random",
        "config": model.checkpoint_config(),
        "inputs": [
            {"name": "token_ids", "dtype": "int64", "shape": [1, "sequence_length"]},
            {"name": "initial_state", "dtype": "float32",
             "shape": [config.layers, 1, config.hidden_size]},
        ],
        "outputs": [
            {"name": "next_logits", "dtype": "float32", "shape": [1, config.vocab_size]},
            {"name": "next_state", "dtype": "float32",
             "shape": [config.layers, 1, config.hidden_size]},
        ],
        "training": payload.get("training", {}),
        "validation": payload.get("validation", {}),
        "quality_note": (
            "This is a newly trained PAC-native seed model. A successful export proves numerical "
            "parity only; natural dialogue quality and grounding require held-out and live evaluation."
        ),
    }
    target = manifest_path or output_path.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "model_path": str(output_path),
        "manifest_path": str(target),
        "model_family": MODEL_FAMILY,
        "pretrained_weights": False,
        "hidden_size": config.hidden_size,
        "layers": config.layers,
        "vocab_size": config.vocab_size,
    }


def _verify_runtime_parity(
    wrapper: PACLanguageStepExport, model: PACLanguageModel, model_path: Path
) -> None:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1937)
    state = model.initial_state(1, device="cpu")
    for step, token_values in enumerate((
        [BOS_TOKEN, 80, 65, 67, 45, 76, 65, 78, 71],
        [72], [101], [108], [108], [111],
    )):
        tokens = torch.tensor([token_values], dtype=torch.long)
        with torch.no_grad():
            expected_logits, expected_state = wrapper(tokens, state)
        actual_logits, actual_state = session.run(
            ["next_logits", "next_state"],
            {
                "token_ids": tokens.numpy(),
                "initial_state": state.numpy(),
            },
        )
        expected = expected_logits.numpy()
        if not np.allclose(expected, actual_logits, rtol=1.0e-4, atol=1.0e-5):
            delta = float(np.max(np.abs(expected - actual_logits)))
            raise RuntimeError(f"PAC language ONNX logits mismatch at step {step}: {delta}")
        if not np.allclose(expected_state.numpy(), actual_state, rtol=1.0e-4, atol=1.0e-5):
            delta = float(np.max(np.abs(expected_state.numpy() - actual_state)))
            raise RuntimeError(f"PAC language recurrent state mismatch at step {step}: {delta}")
        state = torch.from_numpy(actual_state.copy())


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export and parity-check PAC's own language model")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/pac_language_checkpoint.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/pac_language_step.onnx"))
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    result = export_language_checkpoint(args.checkpoint, args.output, args.manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

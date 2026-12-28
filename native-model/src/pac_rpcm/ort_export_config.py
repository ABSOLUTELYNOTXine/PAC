from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def normalize_ort_export_config(model_dir: Path) -> dict[str, Any]:
    """Normalize optional Hugging Face config fields for the pinned ORT GenAI builder.

    ORT GenAI 0.20.0 iterates config.rope_scaling whenever the attribute exists.
    Hugging Face represents the default, unscaled RoPE mode as JSON null, which
    makes that builder raise TypeError. An empty mapping preserves the intended
    default RoPE behaviour while satisfying the builder contract.
    """
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config was not found: {config_path}")

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Model config is not valid JSON: {config_path}") from error

    if not isinstance(config, dict):
        raise ValueError("The Hugging Face model config must be a JSON object.")

    rope_scaling = config.get("rope_scaling")
    if rope_scaling is None:
        config["rope_scaling"] = {}
    elif not isinstance(rope_scaling, dict):
        raise ValueError("rope_scaling must be null or a JSON object.")

    temporary_path = config_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(config_path)
    return config


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize optional model config values for ONNX Runtime GenAI export."
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    arguments = parser.parse_args()
    config = normalize_ort_export_config(arguments.model_dir)
    print(
        "ORT export config ready: "
        f"model_type={config.get('model_type', 'unknown')}, "
        f"rope_scaling={config.get('rope_scaling')!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

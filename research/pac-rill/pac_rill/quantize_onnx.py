from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize_model(source: Path, target: Path) -> tuple[int, int]:
    if not source.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {source}")
    if source.resolve() == target.resolve():
        raise ValueError("Quantized output must not overwrite the FP32 source model")
    target.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(source),
        model_output=str(target),
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    graph = onnx.load(str(target))
    onnx.checker.check_model(graph)
    return source.stat().st_size, target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a dynamically quantized INT8-weight PAC-Rill ONNX model"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("exports/pac-rill-step-int8.onnx"))
    args = parser.parse_args()

    source_bytes, target_bytes = quantize_model(args.source, args.out)
    ratio = target_bytes / source_bytes if source_bytes else 0.0
    print(f"fp32_onnx_bytes={source_bytes}")
    print(f"int8_onnx_bytes={target_bytes}")
    print(f"quantized_to_fp32_size_ratio={ratio:.4f}")
    print(f"quantized_model={args.out.resolve()}")


if __name__ == "__main__":
    main()

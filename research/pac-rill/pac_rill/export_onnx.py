from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from .model import PACRillConfig, PACRillLM, RillState


class ExportWrapper(nn.Module):
    def __init__(self, model: PACRillLM) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        fast: torch.Tensor,
        slow: torch.Tensor,
        event: torch.Tensor,
        ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, state = self.model(input_ids, RillState(fast, slow, event, ring))
        return logits, state.fast, state.slow, state.event, state.ring


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained PAC-Rill to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("pac-rill.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "pac-rill-v1":
        raise ValueError("Unsupported checkpoint format")
    model = PACRillLM(PACRillConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    wrapper = ExportWrapper(model).eval()
    initial = model.initial_state(1)
    example_ids = torch.ones((1, 4), dtype=torch.long)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        (example_ids, initial.fast, initial.slow, initial.event, initial.ring),
        str(args.out),
        input_names=["input_ids", "fast", "slow", "event", "ring"],
        output_names=["logits", "next_fast", "next_slow", "next_event", "next_ring"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "fast": {0: "batch"},
            "slow": {0: "batch"},
            "event": {0: "batch"},
            "ring": {0: "batch"},
            "logits": {0: "batch", 1: "sequence"},
            "next_fast": {0: "batch"},
            "next_slow": {0: "batch"},
            "next_event": {0: "batch"},
            "next_ring": {0: "batch"},
        },
        opset_version=args.opset,
        dynamo=False,
    )
    print(f"exported={args.out.resolve()}")
    print(f"parameters={model.parameter_count}")


if __name__ == "__main__":
    main()

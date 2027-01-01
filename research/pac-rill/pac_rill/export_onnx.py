from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from .generate import load_model_checkpoint
from .model import PACRillLM, RillState


class SingleStepExport(nn.Module):
    def __init__(self, model: PACRillLM) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        token_ids: torch.Tensor,
        fast: torch.Tensor,
        slow: torch.Tensor,
        event: torch.Tensor,
        ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, state, _ = self.model.step(
            token_ids,
            RillState(fast, slow, event, ring),
        )
        return logits, state.fast, state.slow, state.event, state.ring


def export_and_verify(model: PACRillLM, output_path: Path, opset: int = 17) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    wrapper = SingleStepExport(model).eval()
    initial = model.initial_state(2)
    token_ids = torch.tensor([65, 258], dtype=torch.long)
    state_inputs = (initial.fast, initial.slow, initial.event, initial.ring)
    input_names = ["token_ids", "fast", "slow", "event", "ring"]
    output_names = [
        "logits",
        "next_fast",
        "next_slow",
        "next_event",
        "next_ring",
    ]
    dynamic_axes = {
        name: {0: "batch"}
        for name in input_names + output_names
    }

    torch.onnx.export(
        wrapper,
        (token_ids, *state_inputs),
        str(output_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    graph = onnx.load(str(output_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(
        str(output_path),
        providers=["CPUExecutionProvider"],
    )

    expected = wrapper(token_ids, *state_inputs)
    feed = {
        "token_ids": token_ids.cpu().numpy(),
        "fast": initial.fast.cpu().numpy(),
        "slow": initial.slow.cpu().numpy(),
        "event": initial.event.cpu().numpy(),
        "ring": initial.ring.cpu().numpy(),
    }
    actual = session.run(output_names, feed)
    for name, expected_tensor, actual_array in zip(output_names, expected, actual):
        np.testing.assert_allclose(
            expected_tensor.detach().cpu().numpy(),
            actual_array,
            rtol=2e-4,
            atol=2e-5,
            err_msg=f"ONNX mismatch for {name}",
        )

    dynamic_batch_tokens = np.asarray([66], dtype=np.int64)
    dynamic_batch_state = model.initial_state(1)
    dynamic_feed = {
        "token_ids": dynamic_batch_tokens,
        "fast": dynamic_batch_state.fast.numpy(),
        "slow": dynamic_batch_state.slow.numpy(),
        "event": dynamic_batch_state.event.numpy(),
        "ring": dynamic_batch_state.ring.numpy(),
    }
    dynamic_outputs = session.run(output_names, dynamic_feed)
    if dynamic_outputs[0].shape != (1, model.config.vocab_size):
        raise AssertionError("ONNX graph did not preserve the dynamic batch dimension")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and numerically verify the PAC-Rill single-token ONNX graph"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("exports/pac-rill-step.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if args.opset < 17:
        raise ValueError("opset 17 or newer is required")
    model = load_model_checkpoint(args.checkpoint, torch.device("cpu"))
    export_and_verify(model, args.out, args.opset)
    print(f"verified_onnx={args.out.resolve()}")
    print(f"parameters={model.parameter_count}")


if __name__ == "__main__":
    main()

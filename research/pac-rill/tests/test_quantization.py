import tempfile
import unittest

import numpy as np
from pathlib import Path

try:
    import onnx
    import onnxruntime
except ImportError:
    onnx = None
    onnxruntime = None

from pac_rill.export_onnx import export_and_verify
from pac_rill.model import PACRillConfig, PACRillLM
from pac_rill.quantize_onnx import quantize_model


@unittest.skipUnless(onnx is not None and onnxruntime is not None, "ONNX extras are not installed")
class QuantizationTests(unittest.TestCase):
    def test_dynamic_int8_model_is_valid_and_runnable(self) -> None:
        model = PACRillLM(
            PACRillConfig(d_model=16, memory_window=3, microsteps=1)
        ).eval()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fp32_path = root / "pac-rill-fp32.onnx"
            int8_path = root / "pac-rill-int8.onnx"
            export_and_verify(model, fp32_path)
            source_size, quantized_size = quantize_model(fp32_path, int8_path)
            self.assertGreater(source_size, 0)
            self.assertGreater(quantized_size, 0)
            graph = onnx.load(str(int8_path))
            onnx.checker.check_model(graph)
            session = onnxruntime.InferenceSession(
                str(int8_path),
                providers=["CPUExecutionProvider"],
            )
            self.assertTrue(session.get_inputs())
            self.assertTrue(session.get_outputs())
            state = model.initial_state(1)
            outputs = session.run(
                None,
                {
                    "token_ids": np.asarray([65], dtype=np.int64),
                    "fast": state.fast.numpy(),
                    "slow": state.slow.numpy(),
                    "event": state.event.numpy(),
                    "ring": state.ring.numpy(),
                },
            )
            self.assertEqual(tuple(outputs[0].shape), (1, model.config.vocab_size))
            self.assertTrue(np.isfinite(outputs[0]).all())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

try:
    import onnx
    import onnxruntime
except ImportError:
    onnx = None
    onnxruntime = None

from pac_rill.export_onnx import export_and_verify
from pac_rill.model import PACRillConfig, PACRillLM


@unittest.skipUnless(onnx is not None and onnxruntime is not None, "ONNX extras are not installed")
class ONNXTests(unittest.TestCase):
    def test_single_step_graph_matches_pytorch_and_dynamic_batch(self) -> None:
        model = PACRillLM(
            PACRillConfig(d_model=16, memory_window=3, microsteps=1)
        ).eval()
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "pac-rill-step.onnx"
            export_and_verify(model, target)
            self.assertTrue(target.exists())
            self.assertGreater(target.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

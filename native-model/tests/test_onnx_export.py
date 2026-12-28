import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import onnx
import torch
from pac_rpcm.brain import PACBrain, PACBrainConfig
from pac_rpcm.brain_training import BRAIN_CHECKPOINT_VERSION, DATASET_SCHEMA_VERSION
from pac_rpcm.export_onnx import export_brain_checkpoint


class PACBrainOnnxExportTests(unittest.TestCase):
    def test_exported_stateful_step_matches_pytorch_and_emits_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = PACBrainConfig(hidden_size=32, memory_slots=8)
            brain = PACBrain(config).eval()
            checkpoint = root / "checkpoint.pt"
            model_path = root / "pac_brain_step.onnx"
            manifest_path = root / "pac_brain_step.json"

            torch.save(
                {
                    "model_family": "PACBrain",
                    "brain_checkpoint_version": BRAIN_CHECKPOINT_VERSION,
                    "observation_schema_version": DATASET_SCHEMA_VERSION,
                    "config": config.__dict__,
                    "state_dict": brain.state_dict(),
                    "optimizer_state_dict": {},
                    "training": {"total_epochs": 1},
                    "evaluation": {},
                },
                checkpoint,
            )

            report = export_brain_checkpoint(checkpoint, model_path, manifest_path)
            self.assertTrue(model_path.is_file())
            self.assertGreater(model_path.stat().st_size, 0)
            graph = onnx.load(str(model_path))
            onnx_metadata = {item.key: item.value for item in graph.metadata_props}
            self.assertEqual(onnx_metadata["pac.model_family"], "PACBrain")
            self.assertEqual(onnx_metadata["pac.inference_contract_version"], "1")
            self.assertEqual(onnx_metadata["pac.observation_schema_version"], "2")
            self.assertEqual(onnx_metadata["pac.observation_size"], "128")
            self.assertEqual(onnx_metadata["pac.action_size"], "12")
            self.assertEqual(onnx_metadata["pac.hidden_size"], "32")
            self.assertEqual(onnx_metadata["pac.memory_slots"], "8")
            self.assertEqual(report["schema_version"], DATASET_SCHEMA_VERSION)
            self.assertEqual(report["input_count"], 9)
            self.assertEqual(report["output_count"], 12)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "ONNX")
            self.assertEqual(manifest["observation_schema_version"], 2)
            self.assertEqual(manifest["inputs"][7]["dtype"], "bool")
            self.assertEqual(manifest["inputs"][8]["dtype"], "int64")
            self.assertIn("next_memory_cursor", manifest["outputs"])
            output_specs = {item["name"]: item for item in manifest["output_specs"]}
            self.assertEqual(output_specs["predicted_log_variance"]["shape"], [1, 1])
            self.assertEqual(output_specs["attention_salience"]["shape"], [1, 1])
            self.assertEqual(output_specs["next_memory_valid"]["dtype"], "bool")
            self.assertIn("Forge emits the same", manifest["runtime_note"])


if __name__ == "__main__":
    unittest.main()

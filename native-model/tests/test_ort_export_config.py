from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pac_rpcm.ort_export_config import normalize_ort_export_config


class OrtExportConfigTests(unittest.TestCase):
    def write_config(self, directory: Path, config: object) -> Path:
        path = directory / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_null_rope_scaling_is_normalized_to_empty_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = self.write_config(directory, {
                "model_type": "llama",
                "rope_scaling": None,
                "hidden_size": 576,
            })

            normalized = normalize_ort_export_config(directory)

            self.assertEqual(normalized["rope_scaling"], {})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), normalized)
            self.assertEqual(normalized["hidden_size"], 576)

    def test_missing_rope_scaling_gets_default_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.write_config(directory, {"model_type": "llama"})

            normalized = normalize_ort_export_config(directory)

            self.assertEqual(normalized["rope_scaling"], {})

    def test_explicit_rope_scaling_parameters_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            original = {
                "model_type": "llama",
                "rope_scaling": {"rope_type": "linear", "factor": 2.0},
            }
            self.write_config(directory, original)

            normalized = normalize_ort_export_config(directory)

            self.assertEqual(normalized, original)

    def test_invalid_rope_scaling_type_is_rejected_without_rewriting_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            original = {"model_type": "llama", "rope_scaling": "linear"}
            path = self.write_config(directory, original)
            before = path.read_text(encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "rope_scaling"):
                normalize_ort_export_config(directory)

            self.assertEqual(path.read_text(encoding="utf-8"), before)

    def test_non_object_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.write_config(directory, ["not", "an", "object"])

            with self.assertRaisesRegex(ValueError, "JSON object"):
                normalize_ort_export_config(directory)

    def test_missing_config_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FileNotFoundError):
                normalize_ort_export_config(Path(temporary))


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import torch

from pac_rill.generate import generate_bytes
from pac_rill.model import PACRillConfig, PACRillLM
from pac_rill.train import (
    corpus_fingerprint,
    load_documents,
    split_documents,
)


class PipelineTests(unittest.TestCase):
    def test_loader_splits_documents_without_byte_level_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a.txt").write_text(
                "First paragraph.\n\nSecond paragraph.", encoding="utf-8"
            )
            record = {
                "messages": [
                    {"role": "user", "content": "Where are you?"},
                    {"role": "assistant", "content": "Near the river."},
                ]
            }
            (root / "b.jsonl").write_text(
                json.dumps(record, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            documents = load_documents(root)
            self.assertEqual(len(documents), 3)
            train_docs, validation_docs = split_documents(documents, 0.34, 7)
            self.assertEqual(len(train_docs) + len(validation_docs), 3)
            self.assertEqual(len(validation_docs), 1)
            self.assertNotEqual(
                corpus_fingerprint(train_docs),
                corpus_fingerprint(validation_docs),
            )

    def test_generator_never_returns_invalid_utf8(self) -> None:
        torch.manual_seed(4)
        model = PACRillLM(PACRillConfig(d_model=16, memory_window=3, microsteps=1))
        result = generate_bytes(
            model,
            "Say hello",
            max_new_bytes=48,
            temperature=0.8,
            top_k=12,
            seed=5,
        )
        result.decode("utf-8", errors="strict")


if __name__ == "__main__":
    unittest.main()

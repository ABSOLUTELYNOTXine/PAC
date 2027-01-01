import json
import tempfile
import unittest
from pathlib import Path

from pac_rill.text_policy import validate_pac_ascii
from pac_rill.train import load_documents


class PACTextPolicyTests(unittest.TestCase):
    def test_accepts_ascii_english_and_normal_whitespace(self) -> None:
        validate_pac_ascii("The subject sees one oak tree.\nInventory: 3 oak planks.")

    def test_rejects_cyrillic_and_other_non_ascii_text(self) -> None:
        with self.assertRaises(ValueError):
            validate_pac_ascii("Привет")
        with self.assertRaises(ValueError):
            validate_pac_ascii("你好")

    def test_rejects_hidden_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            validate_pac_ascii("hello\x00world")
        with self.assertRaises(ValueError):
            validate_pac_ascii("hello\x7fworld")

    def test_training_loader_rejects_non_ascii_dialogue(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = [
                {"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}]},
                {"messages":[{"role":"user","content":"Привет"},{"role":"assistant","content":"Hello"}]},
            ]
            (root / "conversations.jsonl").write_text(
                "\n".join(json.dumps(record, ensure_ascii=False) for record in records),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_documents(root)


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import torch

from pac_rill.codec import ASSISTANT_ID, BOS_ID, END_MESSAGE_ID, USER_ID
from pac_rill.generate import generate_bytes, generate_reply
from pac_rill.model import PACRillConfig, PACRillLM
from pac_rill.train import (
    corpus_fingerprint,
    load_documents,
    load_training_documents,
    split_documents,
)


class PipelineTests(unittest.TestCase):
    def test_loader_splits_documents_without_byte_level_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a.txt").write_text(
                "First paragraph.\n\nSecond paragraph.\n\nFirst paragraph.", encoding="utf-8"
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

    def test_jsonl_training_masks_only_assistant_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = [
                {"messages":[
                    {"role":"system","content":"You are Rill."},
                    {"role":"user","content":"Where are you?"},
                    {"role":"assistant","content":"Near the river."},
                    {"role":"user","content":"Should we stay here?"},
                    {"role":"assistant","content":"We should check the area first."},
                ]},
                {"messages":[
                    {"role":"user","content":"Hello."},
                    {"role":"assistant","content":"Hello there."},
                ]},
            ]
            (root / "dialogue.jsonl").write_text(
                json.dumps(records[0]) + chr(10) + json.dumps(records[1]) + chr(10),
                encoding="utf-8",
            )
            docs = load_training_documents(root)
            self.assertEqual(len(docs), 2)
            first = docs[0]
            tokens = first.tokens.tolist()
            mask = first.loss_mask.tolist()
            user_start = tokens.index(USER_ID) + 1
            assistant_start = tokens.index(ASSISTANT_ID) + 1
            self.assertFalse(any(mask[user_start:user_start + len("Where are you?")]))
            self.assertTrue(all(mask[assistant_start:assistant_start + len("Near the river.")]))
            self.assertTrue(mask[assistant_start + len("Near the river.")])
            second_user = tokens.index(USER_ID, user_start + 1) + 1
            second_assistant = tokens.index(ASSISTANT_ID, assistant_start + 1) + 1
            self.assertFalse(any(mask[second_user:second_user + len("Should we stay here?")]))
            self.assertTrue(all(mask[second_assistant:second_assistant + len("We should check the area first.")]))
            self.assertTrue(mask[second_assistant + len("We should check the area first.")])
            self.assertFalse(mask[tokens.index(ASSISTANT_ID)])

    def test_generator_never_returns_invalid_utf8(self) -> None:
        torch.manual_seed(4)
        model = PACRillLM(PACRillConfig(d_model=16, memory_window=3, microsteps=1))
        with torch.no_grad():
            model.output_bias.fill_(-10.0)
            model.output_bias[65] = 10.0
        result = generate_bytes(
            model,
            "Say hello",
            max_new_bytes=48,
            temperature=0.8,
            top_k=12,
            seed=5,
        )
        result.decode("ascii", errors="strict")
        self.assertTrue(all(value < 128 for value in result))

    def test_generation_stops_at_message_boundary(self) -> None:
        model = PACRillLM(PACRillConfig(d_model=16, memory_window=3, microsteps=1)).eval()
        with torch.no_grad():
            model.output_bias.fill_(-20.0)
            model.output_bias[65] = 20.0
            model.output_bias[END_MESSAGE_ID] = -30.0
            model.output_bias[257] = -30.0
        result = generate_reply(
            model,
            [BOS_ID, USER_ID, *b"Hello", END_MESSAGE_ID, ASSISTANT_ID],
            max_new_bytes=3,
            temperature=0,
            top_k=1,
        )
        self.assertEqual(result.output, b"AAA")
        self.assertEqual(result.stop_token, END_MESSAGE_ID)
        self.assertTrue(torch.isfinite(result.state.fast).all())

    def test_generation_rejects_empty_speech(self) -> None:
        model = PACRillLM(PACRillConfig(d_model=16, memory_window=3, microsteps=1)).eval()
        with torch.no_grad():
            model.output_bias.fill_(-20.0)
            model.output_bias[32] = 50.0
            model.output_bias[257] = 100.0
            model.output_bias[END_MESSAGE_ID] = 90.0
        with self.assertRaisesRegex(RuntimeError, "no visible speech content"):
            generate_reply(
                model,
                [BOS_ID, USER_ID, *b"Hello", END_MESSAGE_ID, ASSISTANT_ID],
                max_new_bytes=2,
                temperature=0,
                top_k=1,
            )

    def test_generation_enforces_prompt_and_output_budgets(self) -> None:
        model = PACRillLM(PACRillConfig(d_model=16, memory_window=3, microsteps=1))
        with self.assertRaisesRegex(ValueError, "context budget"):
            generate_reply(model, [BOS_ID, *([65] * 2048)], max_new_bytes=1)
        with self.assertRaisesRegex(ValueError, "between 1 and 512"):
            generate_reply(
                model,
                [BOS_ID, USER_ID, 65],
                max_new_bytes=513,
            )


if __name__ == "__main__":
    unittest.main()

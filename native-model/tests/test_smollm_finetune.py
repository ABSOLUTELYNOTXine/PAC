from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pac_rpcm.smollm_finetune import encode_dialogue, load_examples, split_examples


class FakeChatTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if len(messages) == 2:
            return [11, 12, 13, 14, 15] if add_generation_prompt else [11, 12, 13, 14]
        return [11, 12, 13, 14, 15, 21, 22, 23, 2]


class PACSmolFineTuneTests(unittest.TestCase):
    def test_prompt_tokens_are_context_only_and_reply_tokens_are_supervised(self):
        input_ids, labels = encode_dialogue(
            FakeChatTokenizer(),
            "[PAC_DIALOGUE_V1]\nMESSAGE=Where is the stream?\nOUTPUT=",
            '{"reply":"I saw it east of camp.","action":"NONE","report_person":"","report_sentiment":"neutral"}',
            1536,
        )
        self.assertEqual(input_ids, [11, 12, 13, 14, 15, 21, 22, 23, 2])
        self.assertEqual(labels[:5], [-100] * 5)
        self.assertEqual(labels[5:], [21, 22, 23, 2])

    def test_dataset_rejects_invalid_or_mislabelled_dialogue(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.jsonl"
            bad = {
                "prompt": "[PAC_DIALOGUE_V1]\nMESSAGE=Hi\nOUTPUT=",
                "completion": json.dumps({
                    "reply": "Hello.",
                    "action": "TELEPORT",
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            }
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_examples(path)

    def test_validation_split_is_stable_and_disjoint(self):
        examples = [(f"prompt-{index}", f"reply-{index}") for index in range(60)]
        train, validation = split_examples(examples, 0.15, 73)
        self.assertEqual(len(train) + len(validation), len(examples))
        self.assertEqual(set(train).intersection(validation), set())
        self.assertEqual(
            (train, validation),
            split_examples(examples, 0.15, 73),
        )


if __name__ == "__main__":
    unittest.main()

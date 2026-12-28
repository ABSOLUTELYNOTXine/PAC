from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pac_rpcm.smollm_finetune import (
    encode_dialogue, is_valid_payload_schema, load_examples,
    parse_structured_output, split_examples,
)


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


    def test_dataset_prompt_receives_the_same_structured_output_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "valid.jsonl"
            rows = []
            for index in range(40):
                rows.append({
                    "prompt": (
                        "[PAC_DIALOGUE_V1]\n"
                        f"SUBJECT=Subject{index}\n"
                        f"MESSAGE=Where is the stream number {index}?\n"
                        "TASK=reply-json\nOUTPUT="
                    ),
                    "completion": json.dumps({
                        "reply": f"I saw stream {index} east of camp.",
                        "action": "NONE",
                        "report_person": "",
                        "report_sentiment": "neutral",
                    }),
                })
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            loaded = load_examples(path)
        prompt = loaded[0][0]
        self.assertIn("FOLLOW_SPEAKER", prompt)
        self.assertIn("COLLECT_VISIBLE_ITEM", prompt)
        self.assertIn("report_person", prompt)
        self.assertEqual(prompt.count("TASK=reply-json"), 1)

    def test_structured_output_requires_exact_keys_and_allowed_action(self):
        valid = parse_structured_output(
            '{"reply":"Come with me.","action":"FOLLOW_SPEAKER",'
            '"report_person":"","report_sentiment":"neutral"}'
        )
        self.assertIsNotNone(valid)
        self.assertTrue(is_valid_payload_schema(valid))

        invalid_action = parse_structured_output(
            '{"reply":"Come with me.","action":"yes",'
            '"report_person":"","report_sentiment":"neutral"}'
        )
        self.assertIsNotNone(invalid_action)
        self.assertFalse(is_valid_payload_schema(invalid_action))

        extra_fields = parse_structured_output(
            '{"reply":"Wait.","action":"NONE","report_person":"",'
            '"report_sentiment":"neutral","mood":"happy"}'
        )
        self.assertFalse(is_valid_payload_schema(extra_fields))

    def test_malformed_or_non_object_generation_is_rejected(self):
        self.assertIsNone(parse_structured_output("not JSON"))
        self.assertIsNone(parse_structured_output('["reply","action"]'))


if __name__ == "__main__":
    unittest.main()

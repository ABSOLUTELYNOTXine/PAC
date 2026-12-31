from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from pac_rpcm.smollm_finetune import (
    ACTION_TOKEN_LOSS_WEIGHT, CPU_MICRO_BATCH_SIZE, MAX_SEQUENCE_LENGTH,
    EXECUTABLE_ACTIONS, encode_dialogue, is_valid_intent_text,
    is_valid_payload_schema, is_valid_review_payload_schema, load_examples,
    normalize_intent_text, training_prompt,
    intention_token_priority_weight, review_token_priority_weight,
    action_class_loss_weights, dialogue_training_group_key,
    dialogue_training_group_loss_weights, evaluate_generation, parse_structured_output,
    accumulation_group_example_count, score_action_predictions, split_examples,
    weighted_causal_lm_batch_loss, action_value_token_mask, review_value_token_mask,
    validate_action_token_coverage, validate_review_token_coverage,
    _has_recent_conversation_context, _message_from_prompt, review_target_status,
    is_valid_private_review_payload,
)


class FakeChatTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if len(messages) == 2:
            return [11, 12, 13, 14, 15] if add_generation_prompt else [11, 12, 13, 14]
        return [11, 12, 13, 14, 15, 21, 22, 23, 2]

    def encode(self, text, add_special_tokens=False):
        action_ids = {
            "NONE": [21],
            "FOLLOW_SPEAKER": [22],
            "STOP": [23],
            "COLLECT_VISIBLE_ITEM": [24, 25],
        }
        if text in action_ids:
            return action_ids[text]
        return [31, 32]

class FakeOffsetTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        result = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result


class FakeEvaluationTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, outputs: list[str]):
        self.outputs = list(outputs)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [10, 11, 12]

    def decode(self, token_ids, skip_special_tokens):
        if not self.outputs:
            raise AssertionError("evaluation requested more generations than expected")
        return self.outputs.pop(0)


class FakeEvaluationModel:
    def __init__(self):
        self.last_generation_kwargs = {}

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        self.last_generation_kwargs = kwargs
        marker = torch.ones((1, 1), dtype=torch.long, device=input_ids.device)
        return torch.cat((input_ids, marker), dim=1)


class PACSmolFineTuneTests(unittest.TestCase):
    def test_cpu_training_uses_memory_bounded_sequence_and_micro_batches(self):
        self.assertEqual(MAX_SEQUENCE_LENGTH, 1024)
        self.assertEqual(CPU_MICRO_BATCH_SIZE, 1)

    def test_prompt_tokens_are_context_only_and_reply_tokens_are_supervised(self):
        input_ids, labels = encode_dialogue(
            FakeChatTokenizer(),
            "[PAC_DIALOGUE_V1]\nMESSAGE=Where is the stream?\nOUTPUT=",
            '{"action":"NONE","report_person":"","report_sentiment":"neutral","reply":"I saw it east of camp."}',
            1536,
        )
        self.assertEqual(input_ids, [11, 12, 13, 14, 15, 21, 22, 23, 2])
        self.assertEqual(labels[:5], [-100] * 5)
        self.assertEqual(labels[5:], [21, 22, 23, 2])

    def test_legacy_completion_keys_are_reordered_to_match_runtime_contract(self):
        rows = []
        for index in range(40):
            rows.append({
                "prompt": (
                    f"[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
                    f"MESSAGE=Where is route {index}?\nTASK=reply-json"
                ),
                "completion": json.dumps({
                    "reply": f"The route is near marker {index}.",
                    "action": "NONE",
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            })

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            examples = load_examples(path)

        self.assertEqual(len(examples), 40)
        canonical = examples[0][1]
        self.assertLess(canonical.index('"action"'), canonical.index('"reply"'))
        self.assertEqual(
            list(json.loads(canonical)),
            [
                "action", "intent_decision", "reviewed_intent", "revised_intent",
                "report_person", "report_sentiment", "reply",
            ],
        )
        self.assertEqual(json.loads(canonical)["intent_decision"], "NONE")
        self.assertEqual(json.loads(canonical)["reviewed_intent"], "")
        self.assertEqual(json.loads(canonical)["revised_intent"], "")

    def test_dataset_rejects_invalid_or_mislabelled_dialogue(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.jsonl"
            bad = {
                "prompt": "[PAC_DIALOGUE_V1]\nMESSAGE=Hi\nOUTPUT=",
                "completion": json.dumps({
                    "reply": "Hello.",
                    "action": 123,
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            }
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_examples(path)

    def test_review_target_must_match_prompt_visible_status(self):
        considered_prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "INTENTIONS=- status=CONSIDERED; intention=warn Flint about the cave\n"
            "MESSAGE=Should I keep this intention?\nTASK=reply-json"
        )
        considered_payload = {
            "intent_decision": "ADOPT",
            "reviewed_intent": "warn Flint about the cave",
        }
        self.assertEqual(
            review_target_status(considered_prompt, considered_payload),
            "CONSIDERED",
        )

        adopted_prompt = considered_prompt.replace(
            "status=CONSIDERED", "status=ADOPTED"
        )
        adopted_payload = {
            "intent_decision": "ABANDON",
            "reviewed_intent": "warn Flint about the cave",
        }
        self.assertEqual(
            review_target_status(adopted_prompt, adopted_payload),
            "ADOPTED",
        )
        with self.assertRaisesRegex(ValueError, "only valid for a CONSIDERED"):
            review_target_status(adopted_prompt, considered_payload)

        mismatched = dict(
            considered_payload,
            reviewed_intent="warn Flint about an unrelated place",
        )
        with self.assertRaisesRegex(ValueError, "not present"):
            review_target_status(considered_prompt, mismatched)

        multiple_prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "INTENTIONS=- status=CONSIDERED; intention=warn Flint about the cave"
            " | - status=ADOPTED; intention=watch the river from higher ground\n"
            "MESSAGE=Which goal should I review?\nTASK=reply-json"
        )
        second_visible = {
            "intent_decision": "ABANDON",
            "reviewed_intent": "watch the river from higher ground",
        }
        self.assertEqual(
            review_target_status(multiple_prompt, second_visible),
            "ADOPTED",
        )


    def test_validation_split_keeps_considered_and_adopted_review_statuses_separate(self):
        examples = []
        for status, decisions in (
            ("CONSIDERED", ("ABANDON", "REVISE")),
            ("ADOPTED", ("ABANDON", "REVISE")),
        ):
            for decision in decisions:
                for index in range(2):
                    reviewed = (
                        "warn Flint about the cave"
                        if decision == "ABANDON" else "watch the river from high ground"
                    )
                    revised = (
                        "" if decision == "ABANDON"
                        else "check the upper river bend after the rain stops"
                    )
                    prompt = (
                        "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
                        f"INTENTIONS=- status={status}; intention={reviewed}\n"
                        f"MESSAGE=Should I review this goal {status} {index}?\nTASK=reply-json"
                    )
                    completion = json.dumps({
                        "action": "NONE",
                        "intent_decision": decision,
                        "reviewed_intent": reviewed,
                        "revised_intent": revised,
                        "report_person": "",
                        "report_sentiment": "neutral",
                        "reply": "I have thought about keeping this goal.",
                    })
                    examples.append((prompt, completion))

        train, validation = split_examples(examples, 0.25, 73)
        for status in ("CONSIDERED", "ADOPTED"):
            for decision in ("ABANDON", "REVISE"):
                self.assertTrue(any(
                    f"status={status}" in prompt
                    and json.loads(target)["intent_decision"] == decision
                    for prompt, target in train
                ))
                self.assertTrue(any(
                    f"status={status}" in prompt
                    and json.loads(target)["intent_decision"] == decision
                    for prompt, target in validation
                ))

    def test_load_examples_rejects_a_review_target_not_visible_in_prompt(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
            "MESSAGE=Should I keep that intention?\nTASK=reply-json"
        )
        completion = json.dumps({
            "action": "NONE",
            "intent_decision": "ADOPT",
            "reviewed_intent": "warn Flint about the cave",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "I will keep it in mind.",
        })
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mismatched.jsonl"
            path.write_text(
                json.dumps({"prompt": prompt, "completion": completion}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not present and eligible"):
                load_examples(path)

    def test_review_payload_schema_accepts_only_valid_decision_field_combinations(self):
        base = {
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "I will think about that.",
        }
        legacy = dict(base)
        self.assertTrue(is_valid_payload_schema(legacy))
        self.assertFalse(is_valid_review_payload_schema(legacy))

        cases = [
            ("NONE", "", "", True),
            ("ADOPT", "warn Flint about the cave", "", True),
            ("ABANDON", "check the lower river bank", "", True),
            ("REVISE", "move closer to the river", "watch the river from higher ground", True),
            ("ADOPT", "", "", False),
            ("ABANDON", "some goal", "unexpected replacement", False),
            ("REVISE", "same wording", "same wording", False),
            ("REVISE", "old goal", "", False),
            ("UNKNOWN", "some goal", "", False),
        ]
        for decision, reviewed, revised, expected in cases:
            with self.subTest(decision=decision, reviewed=reviewed, revised=revised):
                payload = dict(
                    base,
                    intent_decision=decision,
                    reviewed_intent=reviewed,
                    revised_intent=revised,
                )
                self.assertEqual(is_valid_payload_schema(payload), expected)
                self.assertEqual(is_valid_review_payload_schema(payload), expected)

        too_long = dict(
            base,
            intent_decision="ADOPT",
            reviewed_intent="x" * 241,
            revised_intent="",
        )
        self.assertFalse(is_valid_review_payload_schema(too_long))

    def test_training_prompt_supplies_reviewable_intention_context(self):
        source = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "MESSAGE=What are you considering?\nTASK=reply-json"
        )
        built = training_prompt(source)
        self.assertIn("ATTENTION=idle", built)
        self.assertIn("INTENTIONS=No proposed intentions are currently awaiting review.", built)
        self.assertIn("intent_decision must be NONE, ADOPT, ABANDON or REVISE", built)
        self.assertEqual(_message_from_prompt(built), "What are you considering?")
        self.assertTrue(built.index("INTENTIONS=") < built.index("MESSAGE="))

        explicit = source.replace(
            "MESSAGE=What are you considering?",
            "INTENTIONS=- status=CONSIDERED; intention=warn Flint about the cave\n"
            "MESSAGE=What are you considering?",
        )
        explicit_prompt = training_prompt(explicit)
        self.assertIn(
            "INTENTIONS=- status=CONSIDERED; intention=warn Flint about the cave",
            explicit_prompt,
        )
        self.assertEqual(_message_from_prompt(explicit_prompt), "What are you considering?")

    def test_private_review_prompt_uses_the_silent_non_actuating_contract(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "SUBJECT=Ash\nATTENTION=cognitive_goal:consider_proposed_intention:check the river crossing\n"
            "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
            "MESSAGE=You have a quiet moment to reconsider your own current intentions.\n"
            "TASK=reply-json"
        )
        payload = {
            "action": "NONE",
            "intent_decision": "ADOPT",
            "reviewed_intent": "check the river crossing",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }

        built = training_prompt(prompt)
        self.assertIn("MODE=private-intention-review", built)
        self.assertIn("action must be exactly NONE", built)
        self.assertIn("reply must be exactly [SILENCE]", built)
        self.assertIn("private internal deliberation", built)
        self.assertIn("AFFECT=unknown", built)
        self.assertIn("MOTIVATION=unknown", built)
        self.assertEqual(_message_from_prompt(built),
                         "You have a quiet moment to reconsider your own current intentions.")
        self.assertTrue(is_valid_private_review_payload(prompt, payload))
        private_group = dialogue_training_group_key(prompt, json.dumps(payload))
        incoming_group = dialogue_training_group_key(
            prompt.replace("MODE=private-intention-review\n", ""),
            json.dumps(dict(payload, reply="I will keep that in mind.")),
        )
        self.assertTrue(private_group.endswith(":internal_review"))
        self.assertFalse(private_group.endswith(":incoming"))
        self.assertTrue(incoming_group.endswith(":incoming"))

        stateful_prompt = prompt.replace(
            "SUBJECT=Ash\n",
            "SUBJECT=Ash\n"
            "AFFECT=valence=-0.10, arousal=0.40, social_belonging=0.50, grief_load=0.05, uncertainty=0.65\n"
            "MOTIVATION=curiosity=0.68, social_approach=0.63, attention_activation=0.85, focus=cognitive_goal:river\n",
        )
        stateful_built = training_prompt(stateful_prompt)
        self.assertIn("AFFECT=valence=-0.10", stateful_built)
        self.assertIn("MOTIVATION=curiosity=0.68", stateful_built)
        self.assertNotIn("AFFECT=unknown", stateful_built)
        self.assertNotIn("MOTIVATION=unknown", stateful_built)

    def test_private_review_can_propose_a_new_goal_without_an_existing_target(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "SUBJECT=Ash\n"
            "INTENTIONS=No proposed intentions are currently awaiting review.\n"
            "MESSAGE=You have a quiet moment for private deliberation.\nTASK=reply-json"
        )
        payload = {
            "action": "NONE",
            "intent_decision": "PROPOSE",
            "reviewed_intent": "",
            "revised_intent": "check the slope for oak logs",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }

        self.assertTrue(is_valid_payload_schema(payload))
        self.assertTrue(is_valid_review_payload_schema(payload))
        self.assertTrue(is_valid_private_review_payload(prompt, payload))
        self.assertIsNone(review_target_status(prompt, payload))
        self.assertTrue(
            dialogue_training_group_key(prompt, json.dumps(payload)).endswith(":internal_review")
        )

    def test_private_propose_rejects_social_context_missing_text_and_duplicate_goals(self):
        private_prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "INTENTIONS=No proposed intentions are currently awaiting review.\n"
            "MESSAGE=You have a quiet moment.\nTASK=reply-json"
        )
        valid = {
            "action": "NONE",
            "intent_decision": "PROPOSE",
            "reviewed_intent": "",
            "revised_intent": "ask Flint whether the west bank was checked",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }
        with self.assertRaisesRegex(ValueError, "only valid during private"):
            review_target_status(
                private_prompt.replace("MODE=private-intention-review\n", ""),
                valid,
            )
        self.assertFalse(is_valid_private_review_payload(
            private_prompt.replace("MODE=private-intention-review\n", ""),
            valid,
        ))
        self.assertFalse(is_valid_review_payload_schema(
            dict(valid, revised_intent="")
        ))

        duplicate_prompt = private_prompt.replace(
            "INTENTIONS=No proposed intentions are currently awaiting review.",
            "INTENTIONS=- status=CONSIDERED; intention=ask Flint whether the west bank was checked",
        )
        with self.assertRaisesRegex(ValueError, "must not duplicate"):
            review_target_status(duplicate_prompt, valid)

    def test_review_token_mask_and_coverage_include_new_proposed_intention_text(self):
        payload = {
            "action": "NONE",
            "intent_decision": "PROPOSE",
            "reviewed_intent": "",
            "revised_intent": "check the slope for oak logs",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }
        completion = json.dumps(payload, separators=(",", ":"))
        input_ids = [ord(char) for char in completion]
        labels = list(input_ids)
        mask = review_value_token_mask(
            FakeOffsetTokenizer(), completion, input_ids, labels
        )
        self.assertEqual(sum(mask), len("PROPOSE") + len("check the slope for oak logs"))
        coverage = validate_review_token_coverage(
            [("prompt", completion)],
            [(input_ids, labels, [False] * len(labels), 1.0, 1.0, mask,
              review_token_priority_weight(sum(mask)))],
        )
        self.assertIn("PROPOSE", coverage)
        self.assertGreater(coverage["PROPOSE"], 0)

    def test_load_examples_accepts_new_private_goal_proposals_without_existing_targets(self):
        rows = []
        for index in range(40):
            prompt = (
                "[PAC_DIALOGUE_V1]\\nMODE=private-intention-review\\n"
                f"SUBJECT=Ash{index}\\n"
                "AFFECT=valence=0.08, arousal=0.22, social_belonging=0.60, grief_load=0.01, uncertainty=0.35\\n"
                "MOTIVATION=curiosity=0.72, social_approach=0.54, attention_activation=0.62, focus=idle\\n"
                "INTENTIONS=No proposed intentions are currently awaiting review.\\n"
                f"MEMORY=The subject recalls route information {index} but has no current personal intention.\\n"
                f"MESSAGE=You have a quiet moment for private deliberation {index}.\\nTASK=reply-json"
            )
            payload = {
                "action": "NONE",
                "intent_decision": "PROPOSE",
                "reviewed_intent": "",
                "revised_intent": f"compare the river crossing with route marker {index}",
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "[SILENCE]",
            }
            rows.append({"prompt": prompt, "completion": json.dumps(payload)})

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "private-proposals.jsonl"
            path.write_text(
                "\\n".join(json.dumps(row) for row in rows) + "\\n",
                encoding="utf-8",
            )
            examples = load_examples(path)

        target = json.loads(examples[0][1])
        self.assertEqual(target["intent_decision"], "PROPOSE")
        self.assertEqual(target["reviewed_intent"], "")
        self.assertEqual(target["revised_intent"], "compare the river crossing with route marker 0")
        self.assertIn("MODE=private-intention-review", examples[0][0])

    def test_private_propose_is_stratified_into_training_and_holdout(self):
        examples = []
        for index, proposal in enumerate((
            "check the slope for oak logs",
            "ask Flint whether the west bank was checked",
            "inspect the upper river stones after resting",
            "compare the trail near the oak trees with the current route",
        )):
            prompt = (
                "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
                "SUBJECT=Ash\n"
                "INTENTIONS=No proposed intentions are currently awaiting review.\n"
                "MESSAGE=You have a quiet moment for private deliberation.\nTASK=reply-json"
            )
            payload = {
                "action": "NONE",
                "intent_decision": "PROPOSE",
                "reviewed_intent": "",
                "revised_intent": proposal,
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "[SILENCE]",
            }
            examples.append((prompt.replace("SUBJECT=Ash", f"SUBJECT=Ash{index}"), json.dumps(payload)))

        train, held_out = split_examples(examples, 0.25, 73)
        self.assertTrue(any(json.loads(target)["intent_decision"] == "PROPOSE" for _, target in train))
        self.assertTrue(any(json.loads(target)["intent_decision"] == "PROPOSE" for _, target in held_out))
        self.assertEqual(len(held_out), 1)

    def test_private_review_payload_rejects_speech_actions_and_social_reports(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
            "MESSAGE=You have a quiet moment.\nTASK=reply-json"
        )
        valid = {
            "action": "NONE",
            "intent_decision": "NONE",
            "reviewed_intent": "",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }
        self.assertTrue(is_valid_private_review_payload(prompt, valid))
        self.assertFalse(is_valid_private_review_payload(
            prompt, dict(valid, action="FOLLOW_SPEAKER")
        ))
        self.assertFalse(is_valid_private_review_payload(
            prompt, dict(valid, reply="I will keep thinking about it.")
        ))
        self.assertFalse(is_valid_private_review_payload(
            prompt, dict(valid, report_person="Flint", report_sentiment="negative")
        ))

    def test_internal_review_is_a_separate_training_and_holdout_interaction_type(self):
        def row(index, mode):
            message = (
                "You have a quiet moment to reconsider your own current intentions."
                if mode == "internal_review"
                else f"Please keep this goal in mind {index}."
            )
            prompt = (
                "[PAC_DIALOGUE_V1]\n"
                + ("MODE=private-intention-review\n" if mode == "internal_review" else "")
                + "SUBJECT=Ash\n"
                + "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
                + f"MESSAGE={message}\nTASK=reply-json"
            )
            payload = {
                "action": "NONE",
                "intent_decision": "ADOPT",
                "reviewed_intent": "check the river crossing",
                "revised_intent": "",
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "[SILENCE]" if mode == "internal_review" else "I will keep that in mind.",
            }
            return prompt, json.dumps(payload)

        examples = [
            row(1, "internal_review"),
            row(2, "internal_review"),
            row(1, "incoming"),
            row(2, "incoming"),
        ]
        self.assertTrue(dialogue_training_group_key(*examples[0]).endswith(":internal_review"))
        self.assertTrue(dialogue_training_group_key(*examples[2]).endswith(":incoming"))
        train, held_out = split_examples(examples, 0.5, 73)
        for mode in ("internal_review", "incoming"):
            self.assertTrue(any(
                ("MODE=private-intention-review" in prompt) == (mode == "internal_review")
                for prompt, _ in train
            ))
            self.assertTrue(any(
                ("MODE=private-intention-review" in prompt) == (mode == "internal_review")
                for prompt, _ in held_out
            ))

    def test_held_out_report_measures_private_review_as_a_non_speaking_mode(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "SUBJECT=Ash\n"
            "INTENTIONS=- status=ADOPTED; intention=keep watch near the river crossing\n"
            "MESSAGE=You have a quiet moment to reconsider your own current intentions.\n"
            "TASK=reply-json"
        )
        payload = {
            "action": "NONE",
            "intent_decision": "NONE",
            "reviewed_intent": "",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }
        target = json.dumps(payload)
        metrics = evaluate_generation(
            FakeEvaluationModel(),
            FakeEvaluationTokenizer([target]),
            [(prompt, target)],
            torch.device("cpu"),
        )
        internal = metrics["interaction_quality"]["internal_review"]
        self.assertEqual(internal["examples"], 1)
        self.assertEqual(internal["valid_review_schema_rate"], 1.0)
        self.assertEqual(internal["silence_rate"], 1.0)
        self.assertEqual(internal["none_action_rate"], 1.0)

    def test_private_review_prompt_uses_the_silent_non_actuating_contract(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "SUBJECT=Ash\nATTENTION=cognitive_goal:consider_proposed_intention:check the river crossing\n"
            "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
            "MESSAGE=You have a quiet moment to reconsider your own current intentions.\n"
            "TASK=reply-json"
        )
        payload = {
            "action": "NONE",
            "intent_decision": "ADOPT",
            "reviewed_intent": "check the river crossing",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }

        built = training_prompt(prompt)
        self.assertIn("MODE=private-intention-review", built)
        self.assertIn("action must be exactly NONE", built)
        self.assertIn("reply must be exactly [SILENCE]", built)
        self.assertIn("private internal deliberation", built)
        self.assertEqual(
            _message_from_prompt(built),
            "You have a quiet moment to reconsider your own current intentions.",
        )
        self.assertTrue(is_valid_private_review_payload(prompt, payload))
        private_group = dialogue_training_group_key(prompt, json.dumps(payload))
        incoming_prompt = prompt.replace("MODE=private-intention-review\n", "")
        incoming_payload = dict(payload, reply="I will keep that in mind.")
        incoming_group = dialogue_training_group_key(incoming_prompt, json.dumps(incoming_payload))
        self.assertTrue(private_group.endswith(":internal_review"))
        self.assertTrue(incoming_group.endswith(":incoming"))

    def test_private_review_payload_rejects_speech_actions_and_social_reports(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
            "MESSAGE=You have a quiet moment.\nTASK=reply-json"
        )
        valid = {
            "action": "NONE",
            "intent_decision": "NONE",
            "reviewed_intent": "",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }
        self.assertTrue(is_valid_private_review_payload(prompt, valid))
        self.assertFalse(is_valid_private_review_payload(prompt, dict(valid, action="FOLLOW_SPEAKER")))
        self.assertFalse(is_valid_private_review_payload(prompt, dict(valid, reply="I will keep thinking about it.")))
        self.assertFalse(is_valid_private_review_payload(
            prompt, dict(valid, report_person="Flint", report_sentiment="negative")
        ))

    def test_internal_review_is_a_separate_training_and_holdout_interaction_type(self):
        def row(index, mode):
            message = (
                "You have a quiet moment to reconsider your own current intentions."
                if mode == "internal_review"
                else f"Please keep this goal in mind {index}."
            )
            prompt = (
                "[PAC_DIALOGUE_V1]\n"
                + ("MODE=private-intention-review\n" if mode == "internal_review" else "")
                + "SUBJECT=Ash\n"
                + "INTENTIONS=- status=CONSIDERED; intention=check the river crossing\n"
                + f"MESSAGE={message}\nTASK=reply-json"
            )
            payload = {
                "action": "NONE",
                "intent_decision": "ADOPT",
                "reviewed_intent": "check the river crossing",
                "revised_intent": "",
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "[SILENCE]" if mode == "internal_review" else "I will keep that in mind.",
            }
            return prompt, json.dumps(payload)

        examples = [
            row(1, "internal_review"),
            row(2, "internal_review"),
            row(1, "incoming"),
            row(2, "incoming"),
        ]
        self.assertTrue(dialogue_training_group_key(*examples[0]).endswith(":internal_review"))
        self.assertTrue(dialogue_training_group_key(*examples[2]).endswith(":incoming"))
        train, held_out = split_examples(examples, 0.5, 73)
        for mode in ("internal_review", "incoming"):
            self.assertTrue(any(
                ("MODE=private-intention-review" in prompt) == (mode == "internal_review")
                for prompt, _ in train
            ))
            self.assertTrue(any(
                ("MODE=private-intention-review" in prompt) == (mode == "internal_review")
                for prompt, _ in held_out
            ))

    def test_held_out_report_measures_private_review_as_a_non_speaking_mode(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nMODE=private-intention-review\n"
            "SUBJECT=Ash\n"
            "INTENTIONS=- status=ADOPTED; intention=keep watch near the river crossing\n"
            "MESSAGE=You have a quiet moment to reconsider your own current intentions.\n"
            "TASK=reply-json"
        )
        payload = {
            "action": "NONE",
            "intent_decision": "NONE",
            "reviewed_intent": "",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "[SILENCE]",
        }
        target = json.dumps(payload)
        metrics = evaluate_generation(
            FakeEvaluationModel(),
            FakeEvaluationTokenizer([target]),
            [(prompt, target)],
            torch.device("cpu"),
        )
        internal = metrics["interaction_quality"]["internal_review"]
        self.assertEqual(internal["examples"], 1)
        self.assertEqual(internal["valid_review_schema_rate"], 1.0)
        self.assertEqual(internal["silence_rate"], 1.0)
        self.assertEqual(internal["none_action_rate"], 1.0)

    def test_load_examples_preserves_explicit_review_decision_and_target(self):
        rows = []
        for index in range(40):
            payload = {
                "action": "NONE",
                "intent_decision": "ADOPT" if index == 0 else "NONE",
                "reviewed_intent": "warn Flint about the cave" if index == 0 else "",
                "revised_intent": "",
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "I will keep that in mind." if index == 0 else f"Reply {index}.",
            }
            rows.append({
                "prompt": (
                    f"[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
                    f"INTENTIONS=- status=CONSIDERED; intention=warn Flint about the cave\n"
                    f"MESSAGE=Message {index}?\nTASK=reply-json"
                ),
                "completion": json.dumps(payload),
            })

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            examples = load_examples(path)

        canonical = json.loads(examples[0][1])
        self.assertEqual(canonical["intent_decision"], "ADOPT")
        self.assertEqual(canonical["reviewed_intent"], "warn Flint about the cave")
        self.assertEqual(canonical["revised_intent"], "")

    def test_held_out_metrics_measure_review_schema_and_decision_accuracy(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "INTENTIONS=- status=CONSIDERED; intention=warn Flint about the cave\n"
            "MESSAGE=Should I keep that intention?\nTASK=reply-json"
        )
        payload = {
            "action": "NONE",
            "intent_decision": "ADOPT",
            "reviewed_intent": "warn Flint about the cave",
            "revised_intent": "",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "I will keep that as a goal, but I have not acted on it.",
        }
        target = json.dumps(payload)
        metrics = evaluate_generation(
            FakeEvaluationModel(),
            FakeEvaluationTokenizer([target]),
            [(prompt, target)],
            torch.device("cpu"),
        )

        self.assertEqual(metrics["valid_schema_rate"], 1.0)
        self.assertEqual(metrics["valid_review_schema_rate"], 1.0)
        self.assertEqual(metrics["review_decision_accuracy"], 1.0)
        self.assertEqual(metrics["samples"][0]["expected_intent_decision"], "ADOPT")
        self.assertEqual(metrics["samples"][0]["predicted_intent_decision"], "ADOPT")

    def test_open_intent_labels_are_valid_but_not_assumed_executable(self):
        payload = {
            "reply": "I will make a shelter from the materials we have.",
            "action": "BUILD_SHELTER",
            "report_person": "",
            "report_sentiment": "neutral",
        }
        self.assertTrue(is_valid_intent_text("BUILD_SHELTER"))
        self.assertTrue(is_valid_intent_text("kill"))
        self.assertTrue(is_valid_intent_text("go warn Flint about the cave"))
        self.assertTrue(is_valid_intent_text("Move closer, then ask where the workbench is."))
        self.assertEqual(normalize_intent_text("kill"), "kill")
        self.assertEqual(normalize_intent_text("follow_speaker"), "FOLLOW_SPEAKER")
        self.assertTrue(is_valid_payload_schema(payload))
        descriptive_payload = dict(payload, action="go warn Flint about the cave")
        self.assertTrue(is_valid_payload_schema(descriptive_payload))
        self.assertNotIn("BUILD_SHELTER", EXECUTABLE_ACTIONS)
        self.assertTrue(is_valid_intent_text("build shelter"))
        self.assertTrue(is_valid_intent_text("KILLÉ"))
        self.assertEqual(
            normalize_intent_text("Move\ncloser\x00to camp"),
            "Move closer to camp",
        )
        self.assertFalse(is_valid_intent_text(""))
        self.assertFalse(is_valid_intent_text("\x00"))
        self.assertFalse(is_valid_intent_text("x" * 257))
        self.assertFalse(is_valid_intent_text(123))

    def test_free_form_intentions_share_one_loss_class_without_losing_their_text(self):
        examples = [
            ("MESSAGE=We need to leave this place.\nTASK=reply-json", json.dumps({
                "reply": "I think we should move closer to camp.",
                "action": "move closer to camp",
                "report_person": "",
                "report_sentiment": "neutral",
            })),
            ("MESSAGE=Flint should know about the cave.\nTASK=reply-json", json.dumps({
                "reply": "I'll warn Flint about the cave.",
                "action": "warn Flint about the cave",
                "report_person": "",
                "report_sentiment": "neutral",
            })),
            ("MESSAGE=Wait here.\nTASK=reply-json", json.dumps({
                "reply": "I'll stay here.",
                "action": "STOP",
                "report_person": "",
                "report_sentiment": "neutral",
            })),
        ]
        class_weights = action_class_loss_weights(examples)
        self.assertEqual(set(class_weights), {"UNMAPPED_INTENT", "STOP"})
        self.assertAlmostEqual(
            class_weights["UNMAPPED_INTENT"] * 2,
            class_weights["STOP"],
        )
        keys = [dialogue_training_group_key(prompt, target) for prompt, target in examples]
        self.assertEqual(keys[:2], ["UNMAPPED_INTENT:incoming"] * 2)
        self.assertEqual(keys[2], "STOP:incoming")

        group_weights = dialogue_training_group_loss_weights(examples)
        self.assertEqual(group_weights[keys[0]], group_weights[keys[1]])
        self.assertGreater(group_weights[keys[2]], group_weights[keys[0]])

    def test_action_scoring_tracks_a_new_label_as_its_own_class(self):
        scores = score_action_predictions(
            ["NONE", "BUILD_SHELTER"],
            ["NONE", "BUILD_SHELTER"],
        )
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertIn("build_shelter", scores["per_action"])

    def test_held_out_metrics_separate_new_intent_proposals_from_known_actions(self):
        prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "MESSAGE=Night is coming and we need somewhere dry.\nTASK=reply-json"
        )
        expected = json.dumps({
            "reply": "I do not know where we can shelter yet.",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        generated = json.dumps({
            "reply": "We should build a shelter before it gets dark.",
            "action": "BUILD_SHELTER",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        metrics = evaluate_generation(
            FakeEvaluationModel(),
            FakeEvaluationTokenizer([generated]),
            [(prompt, expected)],
            torch.device("cpu"),
        )

        self.assertEqual(metrics["valid_action_rate"], 1.0)
        self.assertEqual(metrics["valid_intent_rate"], 1.0)
        self.assertEqual(metrics["known_action_rate"], 0.0)
        self.assertEqual(metrics["unmapped_intent_rate"], 1.0)
        self.assertIn("build_shelter", metrics["action_classification"]["per_action"])

    def test_held_out_report_separates_initiative_silence_from_spoken_replies(self):
        incoming_prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "MESSAGE=Where is the dry path?\nTASK=reply-json"
        )
        initiative_prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Flint\n"
            "MESSAGE=Speak to Ash only when you have something useful to discuss.\n"
            "TASK=reply-json"
        )
        target = json.dumps({
            "reply": "I saw it east of camp.",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        silence_target = json.dumps({
            "reply": "[SILENCE]",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        model = FakeEvaluationModel()
        tokenizer = FakeEvaluationTokenizer([target, silence_target])

        metrics = evaluate_generation(
            model, tokenizer,
            [(incoming_prompt, target), (initiative_prompt, silence_target)],
            torch.device("cpu"),
        )

        self.assertEqual(metrics["examples"], 2)
        self.assertEqual(metrics["valid_schema_rate"], 1.0)
        self.assertEqual(metrics["nonempty_reply_rate"], 0.5)
        self.assertEqual(metrics["interaction_quality"]["incoming"]["nonempty_reply_rate"], 1.0)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["examples"], 1)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["silence_rate"], 1.0)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["expected_silence_examples"], 1)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["silence_recall"], 1.0)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["silence_precision"], 1.0)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["nonempty_reply_rate"], 0.0)
        self.assertEqual(metrics["interaction_quality"]["initiative"]["none_action_rate"], 1.0)
        self.assertEqual(
            {sample["interaction_type"] for sample in metrics["samples"]},
            {"incoming", "initiative"},
        )
        self.assertTrue(any(
            sample["expected_silence"] == "true"
            for sample in metrics["samples"]
        ))

    def test_review_value_token_mask_covers_explicit_decision_and_reviewed_text(self):
        payload = {
            "action": "NONE",
            "intent_decision": "REVISE",
            "reviewed_intent": "move closer to the river",
            "revised_intent": "watch the river from higher ground",
            "report_person": "",
            "report_sentiment": "neutral",
            "reply": "I will watch from higher ground.",
        }
        completion = json.dumps(payload, separators=(",", ":"))
        input_ids = [ord(char) for char in completion]
        labels = list(input_ids)

        mask = review_value_token_mask(
            FakeOffsetTokenizer(), completion, input_ids, labels
        )

        self.assertEqual(
            sum(mask),
            len("REVISE")
            + len("move closer to the river")
            + len("watch the river from higher ground"),
        )

    def test_review_value_token_mask_is_empty_for_none_and_coverage_tracks_review_classes(self):
        examples = []
        encoded = []
        decisions = {
            "ADOPT": ("warn Flint about the cave", ""),
            "ABANDON": ("approach the cave entrance", ""),
            "REVISE": ("move closer to the river", "watch the river from higher ground"),
            "NONE": ("", ""),
        }
        for decision, (reviewed, revised) in decisions.items():
            payload = {
                "action": "NONE",
                "intent_decision": decision,
                "reviewed_intent": reviewed,
                "revised_intent": revised,
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "I will think about that.",
            }
            completion = json.dumps(payload, separators=(",", ":"))
            input_ids = [ord(char) for char in completion]
            labels = list(input_ids)
            mask = review_value_token_mask(
                FakeOffsetTokenizer(), completion, input_ids, labels
            )
            examples.append(("prompt", completion))
            encoded.append((
                input_ids, labels, [False] * len(labels), 1.0, 1.0,
                mask, review_token_priority_weight(sum(mask))
            ))
            if decision == "NONE":
                self.assertFalse(any(mask))
            else:
                self.assertTrue(any(mask))

        coverage = validate_review_token_coverage(examples, encoded)
        self.assertEqual(set(coverage), {"ADOPT", "ABANDON", "REVISE"})
        self.assertTrue(all(count > 0 for count in coverage.values()))

    def test_incoming_context_is_a_separate_training_group(self):
        target = json.dumps({
            "reply": "The north bank is wet below the upper stones.",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        contextual = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "RECENT_CONVERSATION=Flint: The north bank looks firm. | Ash: I have not checked it.\n"
            "MESSAGE=Did you check the lower stones?\nTASK=reply-json"
        )
        single_turn = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "RECENT_CONVERSATION=No recent conversation with this subject.\n"
            "MESSAGE=Did you check the lower stones?\nTASK=reply-json"
        )

        self.assertEqual(dialogue_training_group_key(contextual, target), "NONE:incoming_contextual")
        self.assertEqual(dialogue_training_group_key(single_turn, target), "NONE:incoming")
        self.assertTrue(_has_recent_conversation_context(contextual))
        self.assertFalse(_has_recent_conversation_context(single_turn))

        empty_history = contextual.replace(
            "RECENT_CONVERSATION=Flint: The north bank looks firm. | Ash: I have not checked it.",
            "RECENT_CONVERSATION=No recent dialogue history is remembered.",
        )
        self.assertFalse(_has_recent_conversation_context(empty_history))
        self.assertEqual(dialogue_training_group_key(empty_history, target), "NONE:incoming")

    def test_initiative_none_action_metric_detects_an_illegal_motion_action(self):
        initiative_prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "MESSAGE=Speak to Flint only when you have something useful to discuss.\\n"
            "TASK=reply-json"
        )
        expected = json.dumps({
            "reply": "[SILENCE]",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        generated = json.dumps({
            "reply": "Come with me.",
            "action": "FOLLOW_SPEAKER",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        metrics = evaluate_generation(
            FakeEvaluationModel(),
            FakeEvaluationTokenizer([generated]),
            [(initiative_prompt, expected)],
            torch.device("cpu"),
        )

        initiative = metrics["interaction_quality"]["initiative"]
        self.assertEqual(initiative["none_action_rate"], 0.0)
        self.assertEqual(metrics["action_classification"]["accuracy"], 0.0)

    def test_generation_report_measures_contextual_incoming_separately(self):
        contextual_prompt = (
            "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
            "RECENT_CONVERSATION=Flint: The north bank looks firm. | Ash: I have not checked it.\n"
            "MESSAGE=Did you check the lower stones?\nTASK=reply-json"
        )
        target = json.dumps({
            "reply": "Only the upper edge. The lower stones are wet.",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        })
        model = FakeEvaluationModel()
        tokenizer = FakeEvaluationTokenizer([target])
        metrics = evaluate_generation(
            model, tokenizer, [(contextual_prompt, target)], torch.device("cpu")
        )

        contextual = metrics["interaction_quality"]["incoming_contextual"]
        self.assertEqual(contextual["examples"], 1)
        self.assertEqual(contextual["valid_schema_rate"], 1.0)
        self.assertEqual(contextual["nonempty_reply_rate"], 1.0)
        self.assertTrue(model.last_generation_kwargs["do_sample"])
        self.assertEqual(model.last_generation_kwargs["temperature"], 0.74)
        self.assertEqual(model.last_generation_kwargs["top_p"], 0.90)
        self.assertEqual(model.last_generation_kwargs["top_k"], 32)
        self.assertEqual(model.last_generation_kwargs["repetition_penalty"], 1.08)

    def test_validation_split_is_stable_disjoint_and_action_stratified(self):
        action_counts = {
            "NONE": 42,
            "FOLLOW_SPEAKER": 10,
            "STOP": 4,
            "COLLECT_VISIBLE_ITEM": 4,
        }
        examples = []
        for action, count in action_counts.items():
            for index in range(count):
                examples.append((
                    f"prompt-{action}-{index}",
                    json.dumps({
                        "reply": f"Reply {index}.",
                        "action": action,
                        "report_person": "",
                        "report_sentiment": "neutral",
                    }),
                ))
        train, validation = split_examples(examples, 0.15, 73)
        self.assertEqual(len(train) + len(validation), len(examples))
        self.assertEqual(set(train).intersection(validation), set())
        self.assertEqual((train, validation), split_examples(examples, 0.15, 73))
        validation_actions = {json.loads(target)["action"] for _, target in validation}
        self.assertEqual(validation_actions, set(action_counts))
        train_actions = {json.loads(target)["action"] for _, target in train}
        self.assertEqual(train_actions, set(action_counts))

    def test_validation_split_stratifies_each_intention_review_decision(self):
        examples = []
        decisions = {
            "ADOPT": ("warn Flint about the cave", ""),
            "ABANDON": ("approach the cave entrance", ""),
            "REVISE": ("move closer to the river", "watch the river from higher ground"),
        }
        for decision, (reviewed, revised) in decisions.items():
            for index in range(3):
                completion = {
                    "action": "NONE",
                    "intent_decision": decision,
                    "reviewed_intent": reviewed,
                    "revised_intent": revised,
                    "report_person": "",
                    "report_sentiment": "neutral",
                    "reply": f"I have considered that choice {index}.",
                }
                prompt = (
                    "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
                    f"INTENTIONS=- status=CONSIDERED; intention={reviewed}\n"
                    f"MESSAGE=Should I review this intention {index}?\nTASK=reply-json"
                )
                examples.append((prompt, json.dumps(completion)))

        train, validation = split_examples(examples, 0.15, 73)
        expected_decisions = set(decisions)
        train_decisions = {
            json.loads(target)["intent_decision"] for _, target in train
        }
        validation_decisions = {
            json.loads(target)["intent_decision"] for _, target in validation
        }

        self.assertEqual(train_decisions, expected_decisions)
        self.assertEqual(validation_decisions, expected_decisions)
        self.assertEqual(len(validation), 3)

    def test_validation_split_keeps_proactive_initiative_examples_in_holdout(self):
        examples = []
        for index in range(40):
            examples.append((
                f"[PAC_DIALOGUE_V1]\nSUBJECT=Ash\nMESSAGE=Where is the river {index}?\nTASK=reply-json",
                json.dumps({
                    "reply": f"It is east of camp, near marker {index}.",
                    "action": "NONE",
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            ))
        for index in range(20):
            examples.append((
                f"[PAC_DIALOGUE_V1]\nSUBJECT=Flint\nMESSAGE=Speak to Ash only when you have something useful to discuss.\nRECENT_CONVERSATION=We checked path {index}.\nTASK=reply-json",
                json.dumps({
                    "reply": f"I found a safer path near marker {index}.",
                    "action": "NONE",
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            ))

        train, validation = split_examples(examples, 0.15, 73)
        initiative_validation = [
            prompt for prompt, _ in validation
            if "MESSAGE=Speak to " in prompt
        ]
        initiative_train = [
            prompt for prompt, _ in train
            if "MESSAGE=Speak to " in prompt
        ]
        self.assertGreaterEqual(len(initiative_validation), 1)
        self.assertGreaterEqual(len(initiative_train), 1)

        silence_examples = []
        for index in range(10):
            silence_examples.append((
                f"[PAC_DIALOGUE_V1]\nSUBJECT=Ash\nMESSAGE=Speak to Flint only when useful.\nRECENT_CONVERSATION=Quiet {index}.",
                json.dumps({
                    "reply": "[SILENCE]",
                    "action": "NONE",
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            ))
        mixed_train, mixed_validation = split_examples(
            examples + silence_examples, 0.15, 73
        )
        silence_validation = [
            prompt for prompt, target in mixed_validation
            if "MESSAGE=Speak to " in prompt and json.loads(target)["reply"] == "[SILENCE]"
        ]
        speech_validation = [
            prompt for prompt, target in mixed_validation
            if "MESSAGE=Speak to " in prompt and json.loads(target)["reply"] != "[SILENCE]"
        ]
        self.assertGreaterEqual(len(silence_validation), 1)
        self.assertGreaterEqual(len(speech_validation), 1)

    def test_validation_split_holds_out_varied_free_form_intentions_as_one_class(self):
        examples = []
        for index, intention in enumerate((
            "move closer to camp",
            "warn Flint about the cave",
            "craft an oak door",
            "keep some distance from the speaker",
        )):
            prompt = (
                "[PAC_DIALOGUE_V1]\\nSUBJECT=Ash\\n"
                f"MESSAGE=Situation {index} needs a different response.\\nTASK=reply-json"
            )
            target = json.dumps({
                "reply": f"I have a plan for situation {index}.",
                "action": intention,
                "report_person": "",
                "report_sentiment": "neutral",
            })
            examples.append((prompt, target))
        for index in range(2):
            prompt = (
                "[PAC_DIALOGUE_V1]\\nSUBJECT=Flint\\n"
                f"MESSAGE=Wait here {index}.\\nTASK=reply-json"
            )
            target = json.dumps({
                "reply": "I'll wait here.",
                "action": "STOP",
                "report_person": "",
                "report_sentiment": "neutral",
            })
            examples.append((prompt, target))

        train, validation = split_examples(examples, 0.25, 17)
        self.assertEqual(len(validation), 2)
        self.assertTrue(any(
            json.loads(target)["action"] in {
                "move closer to camp", "warn Flint about the cave",
                "craft an oak door", "keep some distance from the speaker",
            }
            for _, target in validation
        ))
        self.assertEqual(len(train) + len(validation), len(examples))

    def test_validation_split_keeps_singleton_classes_in_training(self):
        examples = [
            ("none-0", '{"reply":"A.","action":"NONE","report_person":"","report_sentiment":"neutral"}'),
            ("none-1", '{"reply":"B.","action":"NONE","report_person":"","report_sentiment":"neutral"}'),
            ("rare", '{"reply":"C.","action":"STOP","report_person":"","report_sentiment":"neutral"}'),
        ]
        train, validation = split_examples(examples, 0.25, 73)
        self.assertIn(examples[2], train)
        self.assertNotIn(examples[2], validation)

    def test_action_loss_weights_equalize_total_contribution_per_class(self):
        examples = [
            ("n1", '{"reply":"A.","action":"NONE","report_person":"","report_sentiment":"neutral"}'),
            ("n2", '{"reply":"B.","action":"NONE","report_person":"","report_sentiment":"neutral"}'),
            ("n3", '{"reply":"C.","action":"NONE","report_person":"","report_sentiment":"neutral"}'),
            ("n4", '{"reply":"D.","action":"NONE","report_person":"","report_sentiment":"neutral"}'),
            ("f1", '{"reply":"E.","action":"FOLLOW_SPEAKER","report_person":"","report_sentiment":"neutral"}'),
            ("f2", '{"reply":"F.","action":"FOLLOW_SPEAKER","report_person":"","report_sentiment":"neutral"}'),
            ("s1", '{"reply":"G.","action":"STOP","report_person":"","report_sentiment":"neutral"}'),
        ]
        weights = action_class_loss_weights(examples)
        totals = {
            action: sum(
                weights[json.loads(target)["action"]]
                for _, target in examples
                if json.loads(target)["action"] == action
            )
            for action in weights
        }

        self.assertAlmostEqual(totals["NONE"], totals["FOLLOW_SPEAKER"])
        self.assertAlmostEqual(totals["FOLLOW_SPEAKER"], totals["STOP"])
        self.assertLess(weights["NONE"], weights["FOLLOW_SPEAKER"])
        self.assertLess(weights["FOLLOW_SPEAKER"], weights["STOP"])

    def test_accumulation_group_normalizer_uses_partial_tail_size(self):
        self.assertEqual(accumulation_group_example_count(327, 0, 4, 8), 8)
        self.assertEqual(accumulation_group_example_count(327, 1, 4, 8), 8)
        self.assertEqual(accumulation_group_example_count(327, 2, 4, 8), 8)
        self.assertEqual(accumulation_group_example_count(327, 78, 4, 8), 8)
        self.assertEqual(accumulation_group_example_count(327, 79, 4, 8), 8)
        self.assertEqual(accumulation_group_example_count(327, 80, 4, 8), 7)
        self.assertEqual(accumulation_group_example_count(327, 81, 4, 8), 7)

    def test_accumulation_group_normalizer_rejects_invalid_boundaries(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            accumulation_group_example_count(10, 5, 4, 8)
        with self.assertRaisesRegex(ValueError, "divisible"):
            accumulation_group_example_count(10, 0, 3, 8)

    def test_weighted_batched_causal_loss_accepts_per_example_priority_weights(self):
        torch.manual_seed(23)
        logits = torch.randn(2, 4, 7, dtype=torch.float32)
        labels = torch.tensor([
            [1, 2, 3, 4],
            [1, 4, 5, 6],
        ], dtype=torch.long)
        sample_weights = [0.75, 1.25]
        priority_mask = torch.tensor([
            [False, True, False, False],
            [False, True, True, True],
        ], dtype=torch.bool)
        priority_weights = [8.0, 1.0 + 7.0 / 3.0]

        weighted_loss, per_example = weighted_causal_lm_batch_loss(
            logits,
            labels,
            sample_weights,
            2,
            priority_token_mask=priority_mask,
            priority_token_weight=priority_weights,
        )

        token_losses = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].transpose(1, 2),
            labels[:, 1:],
            reduction="none",
        )
        token_weights = torch.where(
            priority_mask[:, 1:],
            torch.tensor(priority_weights, dtype=token_losses.dtype).unsqueeze(1),
            torch.ones_like(token_losses),
        )
        expected_per_example = (
            token_losses * token_weights
        ).sum(dim=1) / token_weights.sum(dim=1)
        expected_batch_loss = (
            expected_per_example[0] * sample_weights[0]
            + expected_per_example[1] * sample_weights[1]
        ) / 2

        torch.testing.assert_close(per_example, expected_per_example)
        torch.testing.assert_close(weighted_loss, expected_batch_loss)

    def test_weighted_batched_causal_loss_rejects_misaligned_priority_weights(self):
        logits = torch.zeros(2, 3, 5)
        labels = torch.tensor([[1, 2, 3], [1, 3, 4]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "one priority-token weight"):
            weighted_causal_lm_batch_loss(
                logits, labels, [1.0, 1.0], 2,
                priority_token_mask=torch.tensor([
                    [False, True, False], [False, True, False]
                ], dtype=torch.bool),
                priority_token_weight=[8.0],
            )

    def test_review_fields_receive_a_separate_fixed_loss_budget(self):
        self.assertEqual(review_token_priority_weight(0), 1.0)
        for token_count in (1, 2, 5, 19, 48):
            weight = review_token_priority_weight(token_count)
            self.assertAlmostEqual(
                token_count * (weight - 1.0),
                ACTION_TOKEN_LOSS_WEIGHT - 1.0,
            )
            self.assertGreaterEqual(weight, 1.0)
            self.assertLessEqual(weight, ACTION_TOKEN_LOSS_WEIGHT)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            review_token_priority_weight(-1)

    def test_motor_action_and_intention_review_masks_use_independent_weights(self):
        torch.manual_seed(31)
        logits = torch.randn(1, 6, 9, dtype=torch.float32)
        labels = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        action_mask = torch.tensor(
            [[False, True, False, False, False, False]], dtype=torch.bool
        )
        review_mask = torch.tensor(
            [[False, False, True, True, True, False]], dtype=torch.bool
        )
        action_weight = [8.0]
        review_weight = [review_token_priority_weight(3)]

        weighted_loss, per_example = weighted_causal_lm_batch_loss(
            logits,
            labels,
            [1.0],
            1,
            priority_token_mask=action_mask,
            priority_token_weight=action_weight,
            review_token_mask=review_mask,
            review_token_weight=review_weight,
        )

        token_losses = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].transpose(1, 2),
            labels[:, 1:],
            reduction="none",
        )
        token_weights = torch.tensor(
            [[8.0, review_weight[0], review_weight[0], review_weight[0], 1.0]],
            dtype=token_losses.dtype,
        )
        expected = (token_losses * token_weights).sum(dim=1) / token_weights.sum(dim=1)
        torch.testing.assert_close(per_example, expected)
        torch.testing.assert_close(weighted_loss, expected.squeeze(0))

    def test_motor_and_review_priority_masks_reject_overlap(self):
        logits = torch.zeros(1, 4, 5)
        labels = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        shared = torch.tensor([[False, True, False, False]], dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            weighted_causal_lm_batch_loss(
                logits,
                labels,
                [1.0],
                1,
                priority_token_mask=shared,
                priority_token_weight=8.0,
                review_token_mask=shared,
                review_token_weight=2.0,
            )

    def test_weighted_batched_causal_loss_matches_per_example_reference(self):
        torch.manual_seed(19)
        logits = torch.randn(2, 4, 7, dtype=torch.float32, requires_grad=True)
        labels = torch.tensor([
            [1, 2, 3, -100],
            [1, 4, 2, 3],
        ], dtype=torch.long)
        weights = [0.25, 1.5]
        accumulation = 4

        weighted_loss, per_example = weighted_causal_lm_batch_loss(
            logits, labels, weights, accumulation
        )

        first = torch.nn.functional.cross_entropy(
            logits[0, :-1, :], labels[0, 1:], ignore_index=-100
        )
        second = torch.nn.functional.cross_entropy(
            logits[1, :-1, :], labels[1, 1:], ignore_index=-100
        )
        expected = (first * weights[0] + second * weights[1]) / accumulation
        torch.testing.assert_close(per_example, torch.stack((first, second)))
        torch.testing.assert_close(weighted_loss, expected)

        weighted_loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_action_token_mask_covers_only_the_exact_json_action_value(self):
        actions = (
            "NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM",
            'warn "Flint" about the cave',
        )
        examples = []
        encoded = []
        tokenizer = FakeOffsetTokenizer()

        for action in actions:
            completion = json.dumps({
                "action": action,
                "report_person": "",
                "report_sentiment": "neutral",
                "reply": "I will stop here, then follow the path and collect the logs.",
            })
            example = ("prompt", completion)
            examples.append(example)
            completion_ids = tokenizer(
                completion, add_special_tokens=False, return_offsets_mapping=True
            )["input_ids"]
            input_ids = [999, *completion_ids]
            labels = [-100, *completion_ids]
            mask = action_value_token_mask(tokenizer, completion, input_ids, labels)
            encoded.append((input_ids, labels, mask, 1.0, 2.5))

            action_start = completion.index('"action": "') + len('"action": "')
            escaped_action = json.dumps(action)[1:-1]
            expected_positions = list(range(
                1 + action_start,
                1 + action_start + len(escaped_action),
            ))
            self.assertEqual(
                [index for index, marked in enumerate(mask) if marked],
                expected_positions,
            )

        coverage = validate_action_token_coverage(examples, encoded)
        self.assertEqual(coverage, {action: 1 for action in actions})

    def test_action_token_coverage_rejects_an_empty_or_unsupervised_span(self):
        example = ("prompt", json.dumps({
            "action": "FOLLOW_SPEAKER", "reply": "I'm coming",
            "report_person": "", "report_sentiment": "neutral",
        }))
        completion = example[1]
        tokenizer = FakeOffsetTokenizer()
        completion_ids = tokenizer(completion)["input_ids"]
        input_ids = [999, *completion_ids]
        labels = [-100, *completion_ids]
        empty_mask = [False] * len(input_ids)
        encoded = [(input_ids, labels, empty_mask, 1.0)]

        with self.assertRaisesRegex(ValueError, "no supervised tokenizer positions"):
            validate_action_token_coverage([example], encoded)

    def test_action_token_offsets_must_match_the_chat_template_completion(self):
        completion = json.dumps({
            "action": "STOP", "reply": "I'll wait here.",
            "report_person": "", "report_sentiment": "neutral",
        })
        labels = [-100, *[ord(char) for char in completion]]
        wrong_input = [999, *[ord(char) + 1 for char in completion]]

        with self.assertRaisesRegex(ValueError, "do not align with the raw JSON target"):
            action_value_token_mask(
                FakeOffsetTokenizer(), completion, wrong_input, labels
            )

    def test_weighted_batched_causal_loss_prioritizes_action_label_tokens(self):
        logits = torch.tensor([[
            [0.0, 0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.0],
        ]], dtype=torch.float32)
        labels = torch.tensor([[1, 2, 3]], dtype=torch.long)

        weighted_loss, per_example = weighted_causal_lm_batch_loss(
            logits, labels, [1.0], 1,
            priority_token_mask=torch.tensor([[False, True, False]], dtype=torch.bool),
            priority_token_weight=8.0,
        )
        token_losses = torch.nn.functional.cross_entropy(
            logits[0, :-1, :], labels[0, 1:], reduction="none"
        )
        expected = (token_losses[0] * 8.0 + token_losses[1]) / 9.0

        torch.testing.assert_close(per_example[0], expected)
        torch.testing.assert_close(weighted_loss, expected)

    def test_training_prioritizes_action_tokens_with_an_eightfold_weight(self):
        self.assertEqual(ACTION_TOKEN_LOSS_WEIGHT, 8.0)
        self.assertEqual(intention_token_priority_weight("STOP", 1), 8.0)
        self.assertEqual(intention_token_priority_weight("FOLLOW_SPEAKER", 4), 8.0)

    def test_none_action_uses_its_own_fixed_open_intention_loss_budget(self):
        self.assertAlmostEqual(intention_token_priority_weight("NONE", 4), 1.0 + 7.0 / 4.0)
        for token_count in (4, 17, 63):
            weight = intention_token_priority_weight("NONE", token_count)
            self.assertAlmostEqual(
                token_count * (weight - 1.0),
                ACTION_TOKEN_LOSS_WEIGHT - 1.0,
            )
            self.assertLess(weight, ACTION_TOKEN_LOSS_WEIGHT)

    def test_free_form_intention_priority_has_a_fixed_extra_loss_budget(self):
        self.assertEqual(intention_token_priority_weight("warn Flint", 1), 8.0)
        for token_count in (2, 4, 7, 14, 28):
            weight = intention_token_priority_weight(
                "warn Flint about the cave", token_count
            )
            self.assertAlmostEqual(
                token_count * (weight - 1.0),
                ACTION_TOKEN_LOSS_WEIGHT - 1.0,
            )
            self.assertGreaterEqual(weight, 1.0)
            self.assertLessEqual(weight, ACTION_TOKEN_LOSS_WEIGHT)
        with self.assertRaisesRegex(ValueError, "token count"):
            intention_token_priority_weight("warn Flint", 0)

    def test_action_token_loss_weight_rejects_invalid_values(self):
        logits = torch.zeros(1, 3, 5)
        labels = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "priority_token_weight"):
            weighted_causal_lm_batch_loss(
                logits, labels, [1.0], 1,
                priority_token_mask=torch.tensor([[False, True, False]], dtype=torch.bool),
                priority_token_weight=0.5,
            )

    def test_weighted_batched_causal_loss_rejects_misaligned_inputs(self):
        logits = torch.zeros(2, 3, 5)
        labels = torch.full((2, 3), -100, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "one PAC loss weight"):
            weighted_causal_lm_batch_loss(logits, labels, [1.0], 2)
        with self.assertRaisesRegex(ValueError, "gradient_accumulation"):
            weighted_causal_lm_batch_loss(logits, labels, [1.0, 1.0], 0)

    def test_dialogue_group_weights_balance_actions_and_none_interaction_modes(self):
        def example(index, action, message, reply):
            prompt = (
                "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
                f"MESSAGE={message}\nTASK=reply-json\nOUTPUT="
            )
            target = json.dumps({
                "reply": reply,
                "action": action,
                "report_person": "",
                "report_sentiment": "neutral",
            })
            return prompt, target

        examples = (
            [example(i, "NONE", f"Where is stream {i}?", f"East of camp {i}.") for i in range(8)]
            + [example(i, "NONE", "Speak to Flint only when useful.", f"I found a path {i}.")
               for i in range(4)]
            + [example(i, "NONE", "Speak to Flint only when useful.", "[SILENCE]")
               for i in range(2)]
            + [example(i, "FOLLOW_SPEAKER", f"Follow me {i}.", "I'm coming.")
               for i in range(2)]
            + [example(i, "STOP", f"Wait here {i}.", "I'll wait.")
               for i in range(2)]
            + [example(i, "COLLECT_VISIBLE_ITEM", f"Pick up the stick {i}.", "I'll get it.")
               for i in range(2)]
        )
        weights = dialogue_training_group_loss_weights(examples)
        totals: dict[str, float] = {}
        group_totals: dict[str, float] = {}
        for prompt, target in examples:
            action = json.loads(target)["action"]
            group = dialogue_training_group_key(prompt, target)
            totals[action] = totals.get(action, 0.0) + weights[group]
            group_totals[group] = group_totals.get(group, 0.0) + weights[group]

        self.assertAlmostEqual(totals["NONE"], totals["FOLLOW_SPEAKER"])
        self.assertAlmostEqual(totals["FOLLOW_SPEAKER"], totals["STOP"])
        self.assertAlmostEqual(totals["STOP"], totals["COLLECT_VISIBLE_ITEM"])
        self.assertAlmostEqual(
            group_totals["NONE:incoming"],
            group_totals["NONE:initiative_speech"],
        )
        self.assertAlmostEqual(
            group_totals["NONE:initiative_speech"],
            group_totals["NONE:initiative_silence"],
        )
        self.assertGreater(
            weights["NONE:initiative_silence"],
            weights["NONE:initiative_speech"],
        )

    def test_action_loss_weights_reject_empty_or_invalid_targets(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            action_class_loss_weights([])
        with self.assertRaisesRegex(ValueError, "unsupported action target"):
            action_class_loss_weights([("bad", '{"action":123}')])

    def test_action_scoring_measures_semantic_match_not_just_valid_labels(self):
        metrics = score_action_predictions(
            ["NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM"],
            ["NONE", "NONE", "STOP", None],
        )
        self.assertEqual(metrics["examples"], 4)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["per_action"]["follow_speaker"]["recall"], 0.0)
        self.assertEqual(metrics["per_action"]["stop"]["f1"], 1.0)

    def test_action_scoring_rejects_mismatched_or_invalid_targets(self):
        with self.assertRaisesRegex(ValueError, "counts must match"):
            score_action_predictions(["NONE"], [])
        with self.assertRaisesRegex(ValueError, "intention text"):
            score_action_predictions([""], [None])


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
        self.assertIn("FOLLOW_SPEAKER means leave this spot and accompany the speaker", prompt)
        self.assertIn("STOP means remain at the current position and stop moving", prompt)
        self.assertIn("COLLECT_VISIBLE_ITEM means pick up an item", prompt)
        self.assertIn("VISIBLE_COLLECTIBLE_ITEM=none", prompt)
        self.assertIn("report_person", prompt)
        self.assertIn("one plain JSON string", prompt)
        self.assertNotIn('{"action":', prompt)
        self.assertNotIn('"reply":"one or two short natural spoken sentences', prompt)
        self.assertEqual(prompt.count("TASK=reply-json"), 1)

    def test_initiative_training_prompt_uses_a_peer_only_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "initiative.jsonl"
            rows = []
            for index in range(39):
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
            rows.append({
                "prompt": (
                    "[PAC_DIALOGUE_V1]\nSUBJECT=Ash\n"
                    "MESSAGE=Speak to Flint only when you have something useful to discuss.\n"
                    "TASK=reply-json\nOUTPUT="
                ),
                "completion": json.dumps({
                    "reply": "[SILENCE]",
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

        initiative_prompt = next(
            prompt for prompt, _ in loaded
            if _message_from_prompt(prompt).startswith("Speak to ")
        )
        self.assertIn("short, free-form description of an intention", initiative_prompt)
        self.assertIn("known Minecraft actions are not an exhaustive vocabulary", initiative_prompt)
        self.assertIn("Use exactly [SILENCE] when you deliberately choose not to speak", initiative_prompt)
        self.assertNotIn("For incoming messages, answer naturally", initiative_prompt)
        self.assertEqual(initiative_prompt.count("TASK=reply-json"), 1)

    def test_structured_output_requires_exact_keys_and_valid_intent_text(self):
        valid = parse_structured_output(
            '{"reply":"Come with me.","action":"FOLLOW_SPEAKER",'
            '"report_person":"","report_sentiment":"neutral"}'
        )
        self.assertIsNotNone(valid)
        self.assertTrue(is_valid_payload_schema(valid))

        invalid_action = parse_structured_output(
            '{"reply":"Come with me.","action":"",'
            '"report_person":"","report_sentiment":"neutral"}'
        )
        self.assertIsNotNone(invalid_action)
        self.assertFalse(is_valid_payload_schema(invalid_action))

        extra_fields = parse_structured_output(
            '{"reply":"Wait.","action":"NONE","report_person":"",'
            '"report_sentiment":"neutral","mood":"happy"}'
        )
        self.assertFalse(is_valid_payload_schema(extra_fields))

    def test_structured_output_rejects_nested_json_in_the_reply_string(self):
        for nested in ('{"action":"NONE"}', '["hello","there"]', "[nested data]"):
            payload = {
                "reply": nested,
                "action": "NONE",
                "report_person": "",
                "report_sentiment": "neutral",
            }
            with self.subTest(reply=nested):
                self.assertFalse(is_valid_payload_schema(payload))
        self.assertTrue(is_valid_payload_schema({
            "reply": "[SILENCE]",
            "action": "NONE",
            "report_person": "",
            "report_sentiment": "neutral",
        }))
        self.assertFalse(is_valid_payload_schema(None))

    def test_structured_output_rejects_nonempty_placeholder_replies(self):
        for placeholder in ("undefined", "null", "n/a", "TBD", "placeholder"):
            payload = {
                "reply": placeholder,
                "action": "NONE",
                "report_person": "",
                "report_sentiment": "neutral",
            }
            with self.subTest(reply=placeholder):
                self.assertFalse(is_valid_payload_schema(payload))

    def test_malformed_or_non_object_generation_is_rejected(self):
        self.assertIsNone(parse_structured_output("not JSON"))
        self.assertIsNone(parse_structured_output('["reply","action"]'))


    def test_dataset_rejects_duplicate_training_prompts(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicates.jsonl"
            row = {
                "prompt": "[PAC_DIALOGUE_V1]\nMESSAGE=Where is camp?\nTASK=reply-json\nOUTPUT=",
                "completion": json.dumps({
                    "reply": "Camp is near the water.",
                    "action": "NONE",
                    "report_person": "",
                    "report_sentiment": "neutral",
                }),
            }
            rows = [row] + [
                {
                    **row,
                    "prompt": (
                        f"[PAC_DIALOGUE_V1]\nSUBJECT=Subject{index}\n"
                        "MESSAGE=Where is camp?\nTASK=reply-json\nOUTPUT="
                    ),
                }
                for index in range(1, 40)
            ]
            rows[-1] = row
            path.write_text(
                "".join(json.dumps(item) + "\n" for item in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate dialogue prompt"):
                load_examples(path)

    def test_committed_corpus_has_unique_dialogues_and_current_action_examples(self):
        corpus = Path(__file__).resolve().parents[1] / "datasets" / "language" / "seed_dialogues.jsonl"
        examples = load_examples(corpus)
        self.assertGreaterEqual(len(examples), 570)
        for prompt, _ in examples:
            with self.subTest(message_marker=prompt[:80]):
                self.assertEqual(prompt.count("MESSAGE="), 1)
                self.assertEqual(prompt.count("TASK=reply-json"), 1)
                self.assertEqual(prompt.count("OUTPUT="), 1)
                self.assertIn("OUTPUT=Return exactly one JSON object", prompt)
        self.assertEqual(len({prompt for prompt, _ in examples}), len(examples))
        action_counts: dict[str, int] = {}
        for _, target in examples:
            action = json.loads(target)["action"]
            action_counts[action] = action_counts.get(action, 0) + 1
        self.assertTrue(
            {"NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM"}
            .issubset(set(action_counts))
        )
        self.assertTrue(all(is_valid_intent_text(action) for action in action_counts))
        unmapped_examples = sum(
            count for action, count in action_counts.items()
            if action not in EXECUTABLE_ACTIONS
        )
        self.assertGreaterEqual(unmapped_examples, 55)
        self.assertIn("craft three oak doors", action_counts)
        self.assertIn("warn the others about the threat", action_counts)
        open_examples = [
            (prompt, target) for prompt, target in examples
            if json.loads(target)["action"] not in EXECUTABLE_ACTIONS
        ]
        recent_open_examples = [
            (prompt, target) for prompt, target in open_examples
            if _has_recent_conversation_context(prompt)
        ]
        initiative_open_examples = [
            (prompt, target) for prompt, target in open_examples
            if _message_from_prompt(prompt).startswith("Speak to ")
        ]
        self.assertGreaterEqual(len(recent_open_examples), 20)
        self.assertGreaterEqual(len(initiative_open_examples), 5)

        private_review_examples = [
            (prompt, target) for prompt, target in examples
            if "MODE=private-intention-review" in prompt
        ]
        self.assertGreaterEqual(len(private_review_examples), 12)
        private_review_strata = {}
        for prompt, target in private_review_examples:
            payload = json.loads(target)
            self.assertEqual(payload["action"], "NONE")
            self.assertEqual(payload["reply"], "[SILENCE]")
            self.assertEqual(payload["report_person"], "")
            self.assertEqual(payload["report_sentiment"], "neutral")
            self.assertIn("AFFECT=", prompt)
            self.assertIn("MOTIVATION=", prompt)
            decision = payload["intent_decision"]
            if decision != "NONE":
                intentions = prompt.split("INTENTIONS=", 1)[1].split("\n", 1)[0]
                self.assertIn("intention=" + payload["reviewed_intent"], intentions)
                status = "ADOPTED" if "status=ADOPTED" in intentions else "CONSIDERED"
                if decision == "ADOPT":
                    self.assertEqual(status, "CONSIDERED")
                private_review_strata[(decision, status)] = (
                    private_review_strata.get((decision, status), 0) + 1
                )
        for review_key in (
            ("ADOPT", "CONSIDERED"),
            ("ABANDON", "CONSIDERED"),
            ("REVISE", "CONSIDERED"),
            ("ABANDON", "ADOPTED"),
            ("REVISE", "ADOPTED"),
        ):
            self.assertGreaterEqual(private_review_strata.get(review_key, 0), 2)

        # Reports of discoveries are not commands to follow the speaker.
        observational_messages = {
            "I found running water east of here.",
            "There is a cave north of here.",
        }
        for prompt, target in examples:
            if _message_from_prompt(prompt) in observational_messages:
                self.assertEqual("NONE", json.loads(target)["action"])

        # First-person pickup plans belong to the speaker, not the addressed PAC subject.
        speaker_owned_pickups = [
            "I'll grab the sticks that are beside the path.",
            "I'll pick up the two stones. They're right beside the slope.",
            "I'll pick it up. It's still on the ground beside the door.",
            "I'll collect both pieces of leather.",
            "I'll pick it up. We can decide what to make with it later.",
            "I'll gather the four pieces of coal.",
            "I'll collect the feathers from the grass.",
            "I'll take the two logs beside the path.",
            "I'll pick up the three pieces that are visible here.",
            "I'll collect it. I won't assume anything about where it came from.",
            "I'll collect it before we head back.",
        ]
        for prompt, target in examples:
            if _message_from_prompt(prompt) in speaker_owned_pickups:
                self.assertEqual("NONE", json.loads(target)["action"])
        self.assertGreaterEqual(action_counts["NONE"], 180)
        self.assertGreaterEqual(action_counts["FOLLOW_SPEAKER"], 40)
        self.assertGreaterEqual(action_counts["STOP"], 40)
        self.assertGreaterEqual(action_counts["COLLECT_VISIBLE_ITEM"], 40)

        # STOP is a full movement hold, not a vague instruction to avoid one direction.
        explicit_hold_markers = (
            "stop", "wait", "hold", "pause", "stay", "stand", "keep still",
            "don't move", "do not move", "no more walking", "don't follow",
            "do not follow", "don't go anywhere", "keep this spot",
        )
        current_position_markers = (
            "here", "where you are", "stay put", "hold position",
            "hold your place", "hold where you are", "stop there",
            "this patch", "don't go anywhere", "do not go anywhere",
        )
        location_dependent_phrases = (
            "outside", "on this side", "behind that", "behind the",
            "beside the", "before the", "before that", "at the edge",
            "hold back", "follow me", "follow any farther",
            "walk under", "step onto", "crawl inside", "enter until",
        )
        for prompt, target in examples:
            if json.loads(target)["action"] != "STOP":
                continue
            message = _message_from_prompt(prompt).casefold()
            with self.subTest(stop_location=message):
                if any(phrase in message for phrase in location_dependent_phrases):
                    self.assertTrue(
                        any(marker in message for marker in current_position_markers),
                        "Location-dependent STOP must clearly hold the current position.",
                    )
        obsolete_ambiguous_stop_targets = {
            "Stay back from the water for now.",
            "Hold back and let me pass.",
            "Stop following me for now.",
            "Don't follow any farther.",
            "Wait outside. Don't enter until I come back.",
            "Wait on this side. Don't step onto it.",
            "Hold on. Don't walk farther into the mud.",
            "Wait outside until I can see the floor.",
            "Wait. Don't step onto the bridge.",
            "Pause. I need to check this.",
            "Wait for my signal.",
            "Wait until the others catch up.",
            "Hold on. Let me look first.",
            "Stop. Don't walk under that shelf.",
            "Wait here. Don't go underneath it.",
            "Don't go into the trees yet.",
            "Don't go into the water yet.",
            "Stay back. Don't walk under that slope.",
            "Stay behind that rock.",
            "Wait beside the campfire.",
            "Stop on the dry ground for now.",
            "Stop before the ice.",
            "Stop before that patch.",
            "Stop at the edge of the path.",
        }
        for prompt, target in examples:
            if json.loads(target)["action"] != "STOP":
                continue
            message = _message_from_prompt(prompt)
            lowered = message.casefold()
            with self.subTest(stop_message=message):
                self.assertTrue(
                    any(marker in lowered for marker in explicit_hold_markers),
                    "STOP requires an explicit hold/wait instruction.",
                )
                self.assertNotIn(message, obsolete_ambiguous_stop_targets)
        concise_none_replies = sum(
            json.loads(target)["action"] == "NONE"
            and json.loads(target)["reply"].strip().casefold() != "[silence]"
            and len(json.loads(target)["reply"].split()) <= 12
            for _, target in examples
        )
        self.assertGreaterEqual(concise_none_replies, 35)
        def is_initiative_prompt(prompt: str) -> bool:
            message_section = prompt.split("MESSAGE=", 1)[1]
            message = message_section.split("\nTASK=", 1)[0].strip()
            return message.startswith("Speak to ")

        initiative_examples = [
            (prompt, target) for prompt, target in examples
            if is_initiative_prompt(prompt)
        ]
        self.assertGreaterEqual(len(initiative_examples), 84)
        initiative_silences = sum(
            json.loads(target)["reply"].strip().casefold() == "[silence]"
            for _, target in initiative_examples
        )
        self.assertGreaterEqual(initiative_silences, 36)
        self.assertGreaterEqual(len(initiative_examples) - initiative_silences, 48)
        contextual_examples = [
            (prompt, target) for prompt, target in examples
            if not _message_from_prompt(prompt).startswith("Speak to ")
            and _has_recent_conversation_context(prompt)
        ]
        self.assertGreaterEqual(len(contextual_examples), 96)
        multi_turn_context_examples = [
            prompt for prompt, _ in contextual_examples
            if "\n" in prompt.split("RECENT_CONVERSATION=", 1)[1].split("\nMESSAGE=", 1)[0]
        ]
        self.assertGreaterEqual(len(multi_turn_context_examples), 96)
        for _, target in examples:
            self.assertLess(target.index('"action"'), target.index('"reply"'))
        contextual_actions = {
            action: sum(json.loads(target)["action"] == action for _, target in contextual_examples)
            for action in ("NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM")
        }
        self.assertTrue(all(count >= 24 for count in contextual_actions.values()))
        for prompt, target in examples:
            if json.loads(target)["action"] == "COLLECT_VISIBLE_ITEM":
                self.assertIn("VISIBLE_COLLECTIBLE_ITEM=", prompt)
                self.assertNotIn("VISIBLE_COLLECTIBLE_ITEM=none", prompt)


if __name__ == "__main__":
    unittest.main()

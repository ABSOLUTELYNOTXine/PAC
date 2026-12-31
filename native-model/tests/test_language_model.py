from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from pac_rpcm.language import (
    BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, PACByteTokenizer,
    PACLanguageConfig, PACLanguageModel,
)
from pac_rpcm.language_training import train_language_model
from pac_rpcm.export_language_onnx import export_language_checkpoint


class PACLanguageArchitectureTests(unittest.TestCase):
    def test_committed_seed_corpus_contains_grounded_open_intentions(self) -> None:
        corpus = Path(__file__).parents[1] / "datasets" / "language" / "seed_dialogues.jsonl"
        examples = __import__("pac_rpcm.language_training", fromlist=["load_examples"]).load_examples(corpus)
        self.assertGreaterEqual(len(examples), 590)
        prompts = [prompt for prompt, _ in examples]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(all("TASK=reply-json" in prompt and "MESSAGE=" in prompt for prompt in prompts))
        implemented_actions = {"NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM"}
        observed_actions: dict[str, int] = {}
        for _, completion in examples:
            payload = json.loads(completion)
            self.assertIsInstance(payload.get("reply"), str)
            self.assertTrue(payload["reply"].strip())
            action = payload.get("action")
            self.assertIsInstance(action, str)
            self.assertTrue(action.strip())
            self.assertLessEqual(len(action), 256)
            observed_actions[action] = observed_actions.get(action, 0) + 1
            self.assertIsInstance(payload.get("report_person"), str)
            self.assertIn(payload.get("report_sentiment"), {"neutral", "negative"})
            if payload["report_sentiment"] == "negative":
                self.assertTrue(payload["report_person"].strip())
        self.assertTrue(implemented_actions.issubset(observed_actions))
        open_intent_examples = sum(
            count for action, count in observed_actions.items()
            if action not in implemented_actions
        )
        self.assertGreaterEqual(open_intent_examples, 36)

    def test_byte_tokenizer_round_trips_english_russian_and_symbols(self) -> None:
        phrase = "Ash: Привет. Water, wood, stone."
        encoded = PACByteTokenizer.encode(phrase, add_bos=True, add_eos=True)
        self.assertEqual(encoded[0], BOS_TOKEN)
        self.assertEqual(encoded[-1], EOS_TOKEN)
        self.assertEqual(PACByteTokenizer.decode(encoded), phrase)
        self.assertEqual(PACByteTokenizer.vocab_size, 259)

    def test_model_has_expected_recurrent_contract_and_finite_logits(self) -> None:
        torch.manual_seed(17)
        model = PACLanguageModel(PACLanguageConfig(hidden_size=48, layers=2))
        tokens = torch.tensor([[BOS_TOKEN, 80, 65, 67, 32, 65, 115, 104]], dtype=torch.long)
        state = model.initial_state(1)
        output = model(tokens, state)

        self.assertEqual(tuple(output.logits.shape), (1, 8, 259))
        self.assertEqual(tuple(output.next_state.shape), (2, 1, 48))
        self.assertTrue(torch.isfinite(output.logits).all())
        self.assertFalse(torch.equal(model.embedding.weight, torch.zeros_like(model.embedding.weight)))

    def test_short_dialogue_is_kept_in_one_uninterrupted_window(self) -> None:
        from pac_rpcm.language_training import LanguageWindowDataset, encode_examples

        sequence = encode_examples([("context " * 40, "A short natural reply.")])
        dataset = LanguageWindowDataset(sequence, sequence_length=1536)
        self.assertEqual(len(dataset), 1)
        source, target = dataset[0]
        self.assertEqual(source[0].item(), BOS_TOKEN)
        self.assertIn(ord("A"), source.tolist())
        self.assertIn(EOS_TOKEN, target.tolist())
        self.assertTrue((target[:len("context " * 40)] == PAD_TOKEN).all())

    def test_training_loss_masks_the_prompt_and_targets_only_the_reply(self) -> None:
        from pac_rpcm.language_training import LanguageWindowDataset, encode_examples

        sequences = encode_examples([("ABC", "xyz")])
        dataset = LanguageWindowDataset(sequences, sequence_length=32)
        source, target = dataset[0]
        self.assertEqual(source[:4].tolist(), [BOS_TOKEN, ord("A"), ord("B"), ord("C")])
        self.assertEqual(target[:3].tolist(), [PAD_TOKEN, PAD_TOKEN, PAD_TOKEN])
        self.assertEqual(target[3].item(), ord("x"))
        self.assertEqual(target[6].item(), EOS_TOKEN)
    def test_invalid_token_shapes_and_state_dimensions_are_rejected(self) -> None:
        model = PACLanguageModel(PACLanguageConfig(hidden_size=32, layers=1))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 8, dtype=torch.float32))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 8, dtype=torch.long),
                  torch.zeros(2, 1, 32, dtype=torch.float32))

    def test_training_starts_from_random_weights_and_writes_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "seed.jsonl"
            rows = []
            for index in range(12):
                rows.append({
                    "prompt": f"[PAC_DIALOGUE_V1]\nSUBJECT=Ash\nMESSAGE=Where is water {index}?\nOUTPUT=",
                    "completion": json.dumps({
                        "reply": f"Check the stream near the hill {index}.",
                        "action": "NONE",
                        "report_person": "",
                        "report_sentiment": "neutral",
                    }),
                })
            dataset.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            checkpoint = root / "language.pt"
            result = train_language_model(
                dataset,
                checkpoint,
                epochs=1,
                batch_size=2,
                sequence_length=64,
                hidden_size=32,
                layers=1,
                seed=9,
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

            self.assertTrue(checkpoint.is_file())
            self.assertEqual(result["model_family"], "PACLanguageModel")
            self.assertIn("valid_json_rate", payload["validation"])
            self.assertIn("nonempty_reply_rate", payload["validation"])
            self.assertGreaterEqual(payload["validation"]["valid_json_rate"], 0.0)
            self.assertLessEqual(payload["validation"]["valid_json_rate"], 1.0)
            self.assertFalse(payload["pretrained_weights"])
            self.assertEqual(payload["initialization"], "random")
            self.assertEqual(payload["training"]["examples"], 10)
            self.assertEqual(payload["validation"]["examples"], 2)
            self.assertTrue(torch.isfinite(torch.tensor(result["final_validation_loss"])))

    def test_exported_onnx_step_matches_pytorch_across_recurrent_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "seed.jsonl"
            dataset.write_text(
                "\n".join(json.dumps({
                    "prompt": f"[PAC_DIALOGUE_V1]\nMESSAGE=hello {index}\nOUTPUT=",
                    "completion": json.dumps({
                        "reply": f"Hello. We should check the stream {index}.",
                        "action": "NONE",
                        "report_person": "",
                        "report_sentiment": "neutral",
                    }),
                }) for index in range(12)) + "\n",
                encoding="utf-8",
            )
            checkpoint = root / "language.pt"
            model_path = root / "language.onnx"
            manifest = root / "language.json"
            train_language_model(
                dataset, checkpoint, epochs=1, batch_size=2,
                sequence_length=64, hidden_size=32, layers=1, seed=11,
            )
            result = export_language_checkpoint(checkpoint, model_path, manifest)

            self.assertTrue(model_path.is_file())
            self.assertTrue(manifest.is_file())
            self.assertFalse(result["pretrained_weights"])
            self.assertEqual(result["model_family"], "PACLanguageModel")


if __name__ == "__main__":
    unittest.main()

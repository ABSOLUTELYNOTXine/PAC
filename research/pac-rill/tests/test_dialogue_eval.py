import math
import unittest

import torch

from pac_rill.chat import CHAT_SYSTEM_PROMPT
from pac_rill.dialogue_eval import DIALOGUE_PAIRS, evaluate_dialogue_context, score_reply
from pac_rill.model import PACRillConfig, PACRillLM


class DialogueEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(19)
        self.model = PACRillLM(
            PACRillConfig(d_model=16, memory_window=3, microsteps=1)
        ).eval()

    def test_reply_score_is_finite_for_a_multi_turn_context(self) -> None:
        messages = DIALOGUE_PAIRS[0]["left"]
        score = score_reply(self.model, messages, str(DIALOGUE_PAIRS[0]["left_reply"]))
        self.assertTrue(math.isfinite(score))
        self.assertGreater(score, 0.0)

    def test_dialogue_context_report_contains_all_contrastive_probes(self) -> None:
        report = evaluate_dialogue_context(self.model)
        self.assertEqual(report["format"], "pac-rill-dialogue-context-eval-v1")
        self.assertEqual(report["pair_count"], len(DIALOGUE_PAIRS))
        self.assertEqual(len(report["probes"]), len(DIALOGUE_PAIRS))
        self.assertTrue(math.isfinite(float(report["mean_context_margin"])))
        self.assertGreaterEqual(float(report["positive_pair_fraction"]), 0.0)
        self.assertLessEqual(float(report["positive_pair_fraction"]), 1.0)


if __name__ == "__main__":
    unittest.main()

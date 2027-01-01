import unittest

import torch

from pac_rill.codec import BOS_ID, ByteCodec, VOCAB_SIZE
from pac_rill.model import PACRillConfig, PACRillLM


class PACRillTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)
        self.model = PACRillLM(PACRillConfig(d_model=24, memory_window=5, microsteps=2))

    def test_codec_is_raw_utf8(self) -> None:
        text = "PAC speaks English."
        self.assertEqual(ByteCodec.decode(ByteCodec.encode(text)), text)
        self.assertEqual(ByteCodec.encode("A")[0], 65)
        self.assertEqual(BOS_ID, 256)
        self.assertEqual(VOCAB_SIZE, 257)

    def test_forward_shapes_and_finite_values(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (2, 13), dtype=torch.long)
        logits, state = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 13, VOCAB_SIZE))
        self.assertEqual(tuple(state.fast.shape), (2, 24))
        self.assertEqual(tuple(state.ring.shape), (2, 5, 24))
        self.assertTrue(torch.isfinite(logits).all())

    def test_state_can_continue_across_calls(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (1, 9), dtype=torch.long)
        _, state = self.model(tokens[:, :5])
        logits, next_state = self.model(tokens[:, 5:], state)
        self.assertEqual(tuple(logits.shape), (1, 4, VOCAB_SIZE))
        self.assertTrue(torch.isfinite(next_state.event).all())

    def test_training_step_updates_parameters(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (2, 12), dtype=torch.long)
        targets = torch.randint(0, VOCAB_SIZE, (2, 12), dtype=torch.long)
        before = self.model.byte.weight.detach().clone()
        logits, _ = self.model(tokens)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
        )
        loss.backward()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        optimizer.step()
        self.assertGreater(float(loss.item()), 0.0)
        self.assertFalse(torch.equal(before, self.model.byte.weight.detach()))

    def test_parameter_count_is_small(self) -> None:
        self.assertLess(self.model.parameter_count, 100_000)


if __name__ == "__main__":
    unittest.main()

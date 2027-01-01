import unittest

import torch

from pac_rill.codec import (
    ASSISTANT_ID,
    BOS_ID,
    END_MESSAGE_ID,
    EOS_ID,
    USER_ID,
    VOCAB_SIZE,
    ByteCodec,
)
from pac_rill.model import PACRillConfig, PACRillLM, RillState


class PACRillTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)
        self.model = PACRillLM(
            PACRillConfig(d_model=24, memory_window=5, microsteps=2)
        )

    def test_codec_round_trips_unicode(self) -> None:
        text = "PAC: Hello, caf\u00e9 \U0001F30A"
        self.assertEqual(ByteCodec.decode(ByteCodec.encode(text)), text)
        self.assertEqual(ByteCodec.encode("A")[0], 65)

    def test_chat_codec_uses_separate_control_tokens(self) -> None:
        values = ByteCodec.encode_messages(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
        )
        self.assertEqual(values[0], BOS_ID)
        self.assertEqual(values[1], USER_ID)
        self.assertIn(ASSISTANT_ID, values)
        self.assertEqual(values[-1], EOS_ID)
        self.assertEqual(values.count(END_MESSAGE_ID), 2)
        self.assertEqual(ByteCodec.decode(values), "HelloHi")

    def test_forward_shapes_and_finite_values(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (2, 13), dtype=torch.long)
        logits, state = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 13, VOCAB_SIZE))
        self.assertEqual(tuple(state.fast.shape), (2, 24))
        self.assertEqual(tuple(state.ring.shape), (2, 5, 24))
        self.assertTrue(torch.isfinite(logits).all())

    def test_full_sequence_matches_single_step_execution(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (2, 11), dtype=torch.long)
        whole_logits, whole_state = self.model(tokens)
        state = self.model.initial_state(2)
        step_logits = []
        for index in range(tokens.shape[1]):
            logits, state, _ = self.model.step(tokens[:, index], state)
            step_logits.append(logits)
        joined = torch.stack(step_logits, dim=1)
        self.assertTrue(torch.allclose(whole_logits, joined, atol=1e-7, rtol=1e-6))
        for left, right in zip(whole_state, state):
            self.assertTrue(torch.allclose(left, right, atol=1e-7, rtol=1e-6))

    def test_state_can_continue_across_calls(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (1, 9), dtype=torch.long)
        _, state = self.model(tokens[:, :5])
        logits, next_state = self.model(tokens[:, 5:], state)
        self.assertEqual(tuple(logits.shape), (1, 4, VOCAB_SIZE))
        self.assertTrue(torch.isfinite(next_state.event).all())

    def test_independent_subject_states_do_not_alias(self) -> None:
        first = self.model.initial_state(1)
        second = self.model.initial_state(1)
        token_a = torch.tensor([65])
        token_b = torch.tensor([66])
        _, first, _ = self.model.step(token_a, first)
        self.assertTrue(torch.equal(second.fast, torch.zeros_like(second.fast)))
        _, second, _ = self.model.step(token_b, second)
        self.assertFalse(torch.equal(first.fast, second.fast))

    def test_auxiliary_predictor_receives_gradients(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (2, 8), dtype=torch.long)
        _, _, auxiliary = self.model(tokens, return_aux=True)
        auxiliary.mean().backward()
        self.assertIsNotNone(self.model.predict_map.weight.grad)
        self.assertGreater(
            float(self.model.predict_map.weight.grad.abs().sum().item()), 0.0
        )

    def test_training_step_updates_parameters(self) -> None:
        tokens = torch.randint(0, VOCAB_SIZE, (2, 12), dtype=torch.long)
        targets = torch.randint(0, VOCAB_SIZE, (2, 12), dtype=torch.long)
        before = self.model.byte.weight.detach().clone()
        logits, _, auxiliary = self.model(tokens, return_aux=True)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
        ) + 0.05 * auxiliary.mean()
        loss.backward()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(before, self.model.byte.weight.detach()))

    def test_invalid_tokens_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[VOCAB_SIZE]], dtype=torch.long))
        with self.assertRaises(TypeError):
            self.model(torch.tensor([[1.0]]))

    def test_invalid_state_shape_is_rejected(self) -> None:
        state = self.model.initial_state(1)
        invalid = RillState(
            torch.zeros(1, 23),
            state.slow,
            state.event,
            state.ring,
        )
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[65]]), invalid)

    def test_content_attention_reads_the_memory_ring(self) -> None:
        token = torch.tensor([65], dtype=torch.long)
        empty_state = self.model.initial_state(1)
        filled_state = empty_state._replace(
            ring=torch.randn_like(empty_state.ring)
        )
        empty_logits, _, _ = self.model.step(token, empty_state)
        filled_logits, _, _ = self.model.step(token, filled_state)
        self.assertFalse(torch.allclose(empty_logits, filled_logits))

    def test_content_attention_parameters_receive_gradients(self) -> None:
        tokens = torch.randint(0, self.model.config.vocab_size, (1, 12))
        logits, _ = self.model(tokens)
        logits.square().mean().backward()
        self.assertIsNotNone(self.model.memory_query.weight.grad)
        self.assertTrue(torch.isfinite(self.model.memory_query.weight.grad).all())
        self.assertGreater(
            float(self.model.memory_query.weight.grad.abs().sum().item()),
            0.0,
        )

    def test_parameter_count_is_compact(self) -> None:
        self.assertLess(self.model.parameter_count, 100_000)

    def test_default_parameter_count_matches_documented_footprint(self) -> None:
        model = PACRillLM(PACRillConfig())
        self.assertEqual(model.parameter_count, 38_246)
        self.assertEqual(model.parameter_count * 4, 152_984)

    def test_single_step_rejects_invalid_state_and_token(self) -> None:
        state = self.model.initial_state(1)
        with self.assertRaises(ValueError):
            self.model.step(torch.tensor([VOCAB_SIZE], dtype=torch.long), state)
        with self.assertRaises(ValueError):
            self.model.step(torch.tensor([65], dtype=torch.long), RillState(
                torch.zeros(1, 23), state.slow, state.event, state.ring
            ))
        with self.assertRaises(ValueError):
            self.model.step(torch.tensor([[65]], dtype=torch.long), state)

    def test_inference_step_skips_auxiliary_loss(self) -> None:
        state = self.model.initial_state(1)
        _, _, auxiliary = self.model.step(torch.tensor([65]), state)
        self.assertIsNone(auxiliary)


if __name__ == "__main__":
    unittest.main()

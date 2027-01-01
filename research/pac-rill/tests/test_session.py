import unittest

import torch

from pac_rill.model import PACRillConfig, PACRillLM
from pac_rill.session import RillSession, RillSessionPool


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.model = PACRillLM(
            PACRillConfig(d_model=16, memory_window=3, microsteps=1)
        ).eval()

    def test_pool_isolates_subject_states(self) -> None:
        pool = RillSessionPool(self.model, max_subjects=2)
        first = pool.get("subject-a")
        second = pool.get("subject-b")
        first.state = self.model.initial_state(1)
        _, first.state, _ = self.model.step(torch.tensor([65]), first.state)
        self.assertIsNone(second.state)
        self.assertFalse(torch.equal(first.state.fast, torch.zeros_like(first.state.fast)))
        self.assertEqual(set(pool.subject_ids()), {"subject-a", "subject-b"})
        with self.assertRaises(RuntimeError):
            pool.get("subject-c")

    def test_session_state_round_trips(self) -> None:
        original = RillSession(self.model, seed=29)
        original.state = self.model.initial_state(1)
        _, original.state, _ = self.model.step(torch.tensor([91]), original.state)
        original.started = True
        original.turn = 4

        saved = original.state_dict()
        restored = RillSession(self.model, seed=29)
        restored.load_state_dict(saved)
        self.assertTrue(restored.started)
        self.assertEqual(restored.turn, 4)
        for left, right in zip(original.state, restored.state):
            self.assertTrue(torch.equal(left, right))

    def test_invalid_saved_session_state_is_rejected(self) -> None:
        session = RillSession(self.model)
        saved = session.state_dict()
        saved["started"] = True
        saved["state"] = [
            torch.zeros(1, 3),
            torch.zeros(1, 16),
            torch.zeros(1, 16),
            torch.zeros(1, 3, 16),
        ]
        with self.assertRaises(ValueError):
            session.load_state_dict(saved)

    def test_pool_state_round_trips_all_subjects(self) -> None:
        first_pool = RillSessionPool(self.model, max_subjects=5, seed=73)
        session = first_pool.get("tribe-member-1")
        session.state = self.model.initial_state(1)
        _, session.state, _ = self.model.step(torch.tensor([72]), session.state)
        session.started = True
        saved = first_pool.state_dict()

        restored_pool = RillSessionPool(self.model, max_subjects=5, seed=73)
        restored_pool.load_state_dict(saved)
        self.assertEqual(restored_pool.subject_ids(), ("tribe-member-1",))
        restored = restored_pool.get("tribe-member-1")
        self.assertTrue(restored.started)
        for left, right in zip(session.state, restored.state):
            self.assertTrue(torch.equal(left, right))

    def test_session_rejects_non_ascii_game_text(self) -> None:
        session = RillSession(self.model)
        with self.assertRaises(ValueError):
            session.render("\u041f\u0440\u0438\u0432\u0435\u0442")
        with self.assertRaises(ValueError):
            session.render(
                "Say hello",
                world_context="\u0412\u0438\u0434\u0438\u0442 \u0434\u0435\u0440\u0435\u0432\u043e",
            )

    def test_session_state_rejects_different_model_weights(self) -> None:
        original = RillSession(self.model)
        original.state = self.model.initial_state(1)
        original.started = True
        saved = original.state_dict()

        other_model = PACRillLM(
            PACRillConfig(d_model=16, memory_window=3, microsteps=1)
        ).eval()
        restored = RillSession(other_model)
        with self.assertRaises(ValueError):
            restored.load_state_dict(saved)

    def test_render_requires_non_empty_speech_intent(self) -> None:
        session = RillSession(self.model)
        with self.assertRaises(ValueError):
            session.render("")
        with self.assertRaises(ValueError):
            session.render("\u041f\u0440\u0438\u0432\u0435\u0442")

    def test_render_rejects_non_ascii_user_and_world_context(self) -> None:
        session = RillSession(self.model)
        with self.assertRaises(ValueError):
            session.render("Say hello", user_text="\u041f\u0440\u0438\u0432\u0435\u0442")
        with self.assertRaises(ValueError):
            session.render(
                "Say hello",
                world_context="\u0412\u0438\u0434\u0438\u0442 \u0434\u0435\u0440\u0435\u0432\u043e",
            )

    def test_active_session_rejects_mutated_model_weights(self) -> None:
        session = RillSession(self.model)
        session.state = self.model.initial_state(1)
        session.started = True
        with torch.no_grad():
            self.model.output_bias[0].add_(0.25)
        with self.assertRaisesRegex(RuntimeError, "weights changed"):
            session.render("Say hello")
        self.assertIsNone(session.state)
        self.assertFalse(session.started)

    def test_pool_invalidates_all_sessions_after_model_mutation(self) -> None:
        pool = RillSessionPool(self.model, max_subjects=5)
        first = pool.get("subject-one")
        second = pool.get("subject-two")
        first.state = self.model.initial_state(1)
        first.started = True
        second.state = self.model.initial_state(1)
        second.started = True
        with torch.no_grad():
            self.model.output_bias[1].add_(0.25)
        with self.assertRaisesRegex(RuntimeError, "weights changed"):
            pool.get("subject-three")
        self.assertEqual(pool.subject_ids(), ())
        self.assertIsNone(first.state)
        self.assertIsNone(second.state)

    def test_session_rejects_oversized_generation_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 1 and 512"):
            RillSession(self.model, max_new_bytes=513)


if __name__ == "__main__":
    unittest.main()

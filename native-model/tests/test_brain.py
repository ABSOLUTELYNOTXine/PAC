import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import torch
from pac_rpcm.brain import PACBrain, PACBrainConfig


class PACBrainTests(unittest.TestCase):
    def test_shapes_workspace_and_private_memory(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8))
        obs = torch.rand(3, 6, 128) * 2 - 1
        actions = torch.rand(3, 6, 12) * 2 - 1
        out = model(obs, actions)
        self.assertEqual(out.predicted_observations.shape, (3, 6, 128))
        self.assertEqual(out.workspace_weights.shape, (3, 6, 4))
        self.assertTrue(torch.allclose(out.workspace_weights.sum(-1), torch.ones(3, 6), atol=1e-5))
        self.assertEqual(int(out.final_state.memory_valid.sum()), 18)
        self.assertFalse(torch.equal(out.final_state.memory_keys[0], out.final_state.memory_keys[1]))

    def test_separate_subject_states_remain_independent(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8))
        a, b, action = torch.zeros(1, 128), torch.ones(1, 128) * 0.5, torch.zeros(1, 12)
        state_a, state_b = model.step(a, action).final_state, model.step(b, action).final_state
        self.assertFalse(torch.allclose(state_a.recurrent_state, state_b.recurrent_state))
        self.assertTrue(torch.all(state_a.memory_cursor != model.step(a, action, state_a).final_state.memory_cursor))

    def test_streaming_matches_full_sequence(self):
        torch.manual_seed(3)
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8)).eval()
        obs, actions = torch.rand(1, 5, 128) * 2 - 1, torch.rand(1, 5, 12) * 2 - 1
        full, state, streamed = model(obs, actions), None, []
        for i in range(obs.shape[1]):
            one = model.step(obs[:, i], actions[:, i], state)
            state = one.final_state
            streamed.append(one.predicted_observations[:, 0])
        self.assertTrue(torch.allclose(full.predicted_observations, torch.stack(streamed, 1), atol=1e-6))
        self.assertTrue(torch.allclose(full.final_state.recurrent_state, state.recurrent_state, atol=1e-6))

    def test_initial_predictor_equals_persistence_baseline(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8)).eval()
        observation = torch.rand(2, 128) * 2 - 1
        action = torch.rand(2, 12) * 2 - 1
        output = model.step(observation, action)
        self.assertTrue(torch.allclose(output.predicted_observations[:, 0], observation, atol=1e-7))

    def test_counterfactual_predictions_are_action_conditioned(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8)).eval()
        obs, candidates = torch.zeros(2, 128), torch.zeros(2, 3, 12)
        candidates[:, 1, 0], candidates[:, 2, 2] = 1.0, -1.0
        state = model.initial_state(2)
        predictions = model.predict_candidates(obs, candidates, state)
        self.assertEqual(predictions.shape, (2, 3, 128))
        self.assertTrue(torch.equal(state.memory_cursor, torch.zeros(2, dtype=torch.long)))
        wait_state = model.step(obs, candidates[:, 0]).final_state
        move_state = model.step(obs, candidates[:, 1]).final_state
        self.assertFalse(torch.allclose(wait_state.world_state, move_state.world_state))

    def test_memory_retrieval_and_state_round_trip(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8)).eval()
        obs, actions = torch.rand(1, 3, 128) * 2 - 1, torch.zeros(1, 3, 12)
        out = model(obs, actions)
        self.assertTrue(torch.allclose(out.recalled_memory[:, 0], torch.zeros_like(out.recalled_memory[:, 0]), atol=1e-6))
        self.assertGreater(float(out.recalled_memory[:, 1].abs().sum().detach()), 0.0)
        snapshot = model.export_subject_state(out.final_state)
        restored = model.restore_subject_state(snapshot, "cpu")
        self.assertTrue(torch.equal(out.final_state.recurrent_state, restored.recurrent_state))
        restored.memory_keys[0, 0, 0] += 1
        self.assertFalse(torch.equal(out.final_state.memory_keys, restored.memory_keys))

    def test_invalid_inputs_are_rejected(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 2, 127), torch.zeros(1, 2, 12))
        invalid = torch.zeros(1, 2, 128)
        invalid[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            model(invalid, torch.zeros(1, 2, 12))


if __name__ == "__main__":
    unittest.main()

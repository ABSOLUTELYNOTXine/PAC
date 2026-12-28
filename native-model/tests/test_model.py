import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from pac_rpcm import RPCMConfig, RecurrentPredictiveCore
from pac_rpcm.training import train_smoke


class RPCMTests(unittest.TestCase):
    def test_shapes_and_finite_outputs(self):
        model = RecurrentPredictiveCore(RPCMConfig(20, 5, 32))
        observations = torch.randn(3, 7, 20).clamp(-1, 1)
        actions = torch.randn(3, 7, 5).clamp(-1, 1)
        output = model(observations, actions)
        self.assertEqual(output.predicted_observations.shape, (3, 7, 20))
        self.assertEqual(output.predicted_log_variance.shape, (3, 7, 1))
        self.assertEqual(output.attention_salience.shape, (3, 7, 1))
        self.assertEqual(output.final_state.shape, (3, 32))
        self.assertTrue(torch.isfinite(output.predicted_observations).all())
        self.assertTrue(torch.isfinite(output.predicted_log_variance).all())
        self.assertTrue(torch.isfinite(output.attention_salience).all())

    def test_recurrent_state_depends_on_history(self):
        model = RecurrentPredictiveCore(RPCMConfig(8, 3, 16))
        observations_a = torch.zeros(1, 4, 8)
        observations_b = torch.ones(1, 4, 8) * 0.5
        actions = torch.zeros(1, 4, 3)
        state_a = model(observations_a, actions).final_state
        state_b = model(observations_b, actions).final_state
        self.assertFalse(torch.allclose(state_a, state_b))

    def test_predictive_training_reduces_error(self):
        _, losses = train_smoke(steps=160)
        self.assertLess(losses[-1], losses[0] * 0.70)

    def test_invalid_shapes_fail_clearly(self):
        model = RecurrentPredictiveCore(RPCMConfig(8, 3, 16))
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 8), torch.zeros(2, 3))


if __name__ == "__main__":
    unittest.main()

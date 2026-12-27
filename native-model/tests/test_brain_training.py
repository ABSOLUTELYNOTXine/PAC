import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import numpy as np
import torch
from pac_rpcm.brain import PACBrain, PACBrainConfig
from pac_rpcm.brain_training import cognitive_objective, train_brain_dataset


class PACBrainTrainingTests(unittest.TestCase):
    def test_objective_trains_workspace_and_surprise_heads(self):
        model = PACBrain(PACBrainConfig(hidden_size=32, memory_slots=8))
        obs, actions = torch.rand(2, 5, 128) * 2 - 1, torch.rand(2, 4, 12) * 2 - 1
        out = model(obs[:, :-1], actions)
        loss, _ = cognitive_objective(out, obs[:, 1:])
        loss.backward()
        self.assertTrue(torch.isfinite(model.modality_surprise_head.weight.grad).all())
        self.assertTrue(torch.isfinite(model.workspace_scorers[0].weight.grad).all())

    def test_train_eval_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "experiences.npz"
            rng = np.random.default_rng(7)
            obs = rng.uniform(-1, 1, size=(4, 8, 128)).astype(np.float32)
            acts = rng.uniform(-1, 1, size=(4, 7, 12)).astype(np.float32)
            np.savez_compressed(data, observations=obs, actions=acts, schema_version=np.array([1]))
            first = root / "brain.pt"
            metrics = train_brain_dataset(data, first, epochs=1, batch_size=2, device_name="cpu",
                                          hidden_size=32, memory_slots=8, seed=9)
            self.assertTrue(first.exists())
            self.assertGreaterEqual(metrics["final_eval_mse"], 0.0)
            second = root / "resumed.pt"
            train_brain_dataset(data, second, epochs=1, batch_size=2, device_name="cpu",
                                resume_path=first, hidden_size=32, memory_slots=8, seed=9)
            saved = torch.load(second, map_location="cpu", weights_only=True)
            self.assertEqual(saved["training"]["total_epochs"], 2)

    def test_wrong_model_dimensions_cannot_be_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data.npz"
            np.savez_compressed(data, observations=np.zeros((2, 4, 128), dtype=np.float32),
                                actions=np.zeros((2, 3, 12), dtype=np.float32), schema_version=np.array([1]))
            bad = root / "bad.pt"
            torch.save({"brain_checkpoint_version": 2, "observation_schema_version": 1,
                        "config": {"hidden_size": 64}, "state_dict": {},
                        "optimizer_state_dict": {}}, bad)
            with self.assertRaises(ValueError):
                train_brain_dataset(data, root / "out.pt", epochs=1, device_name="cpu",
                                    resume_path=bad, hidden_size=32, memory_slots=8)


if __name__ == "__main__":
    unittest.main()

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from pac_rpcm.sandbox import generate_dataset
from pac_rpcm.training import load_trajectories, train_dataset


class SandboxTrainingTests(unittest.TestCase):
    def test_simulator_dataset_can_train_and_resume_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "episodes.npz"
            checkpoint = root / "rpcm.pt"
            generate_dataset(dataset, episodes=4, steps=6, seed=41)

            observations, actions = load_trajectories(dataset, torch.device("cpu"))
            self.assertEqual(observations.shape, (4, 7, 128))
            self.assertEqual(actions.shape, (4, 6, 12))

            first = train_dataset(
                dataset, checkpoint, epochs=1, batch_size=2, device_name="cpu", seed=5
            )
            self.assertTrue(checkpoint.exists())
            self.assertGreaterEqual(first["initial_eval_mse"], 0.0)
            self.assertGreaterEqual(first["final_eval_mse"], 0.0)

            resumed = train_dataset(
                dataset,
                root / "rpcm-resumed.pt",
                epochs=1,
                batch_size=2,
                device_name="cpu",
                resume_path=checkpoint,
                seed=5,
            )
            self.assertGreaterEqual(resumed["final_eval_mse"], 0.0)

    def test_one_human_demo_can_be_trained_with_chronological_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "one-demo.npz"
            checkpoint = root / "one-demo.pt"
            generate_dataset(dataset, episodes=2, steps=6, seed=11)
            with np.load(dataset, allow_pickle=False) as data:
                observations = data["observations"][:1]
                actions = data["actions"][:1]
            np.savez_compressed(
                dataset,
                observations=observations,
                actions=actions,
                schema_version=np.array([2], dtype=np.int32),
            )

            result = train_dataset(
                dataset, checkpoint, epochs=1, batch_size=1, device_name="cpu", seed=3
            )
            self.assertTrue(checkpoint.exists())
            self.assertGreaterEqual(result["final_eval_mse"], 0.0)


if __name__ == "__main__":
    unittest.main()

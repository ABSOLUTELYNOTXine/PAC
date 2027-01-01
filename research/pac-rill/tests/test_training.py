import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TrainingResumeTests(unittest.TestCase):
    def test_training_checkpoint_resumes_from_saved_optimizer_and_state(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            records = []
            for index in range(3):
                records.append(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Where is subject {index}? " * 12,
                            },
                            {
                                "role": "assistant",
                                "content": f"Subject {index} is near the river. " * 12,
                            },
                        ]
                    }
                )
            (data / "training.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records),
                encoding="utf-8",
            )

            output = root / "model.pt"
            last = root / "model.last.pt"
            common = [
                sys.executable,
                "-m",
                "pac_rill.train",
                "--data",
                str(data),
                "--out",
                str(output),
                "--sequence-length",
                "16",
                "--eval-every",
                "1",
                "--width",
                "8",
                "--window",
                "2",
                "--microsteps",
                "1",
                "--device",
                "cpu",
            ]
            first = subprocess.run(
                common + ["--steps", "1"],
                cwd=package_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertTrue(output.exists())
            self.assertTrue(last.exists())

            resumed = subprocess.run(
                common + ["--steps", "2", "--resume", str(last)],
                cwd=package_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
            self.assertIn("step=2/2", resumed.stdout)

            changed_settings = subprocess.run(
                common + ["--steps", "3", "--sequence-length", "17", "--resume", str(last)],
                cwd=package_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(changed_settings.returncode, 0)
            self.assertIn("Training settings differ", changed_settings.stdout + changed_settings.stderr)


if __name__ == "__main__":
    unittest.main()

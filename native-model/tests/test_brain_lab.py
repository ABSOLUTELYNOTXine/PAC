import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from pac_rpcm.lab import command_to_action
from pac_rpcm.sandbox import ACTION_SIZE


class PACBrainLabTests(unittest.TestCase):
    def test_command_protocol_is_compatible(self):
        action, repeat = command_to_action("mine 8")
        self.assertEqual(action.shape, (ACTION_SIZE,))
        self.assertEqual(action[5], 1.0)
        self.assertEqual(repeat, 8)


if __name__ == "__main__":
    unittest.main()

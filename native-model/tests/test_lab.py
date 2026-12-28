import sys
import unittest

import numpy as np

sys.path.insert(0, "src")

from pac_rpcm.lab import command_to_action


class LabCommandTests(unittest.TestCase):
    def test_movement_and_interaction_commands_map_to_motor_channels(self):
        forward, repeat = command_to_action("forward 3")
        self.assertEqual(repeat, 3)
        self.assertEqual(forward[0], 1.0)

        mine, repeat = command_to_action("mine 8")
        self.assertEqual(repeat, 8)
        self.assertEqual(mine[5], 1.0)

        place, _ = command_to_action("place")
        self.assertEqual(place[6], 1.0)

    def test_hotbar_selection_is_an_explicit_motor_action(self):
        wood, _ = command_to_action("wood")
        self.assertEqual(wood[9], 1.0)
        self.assertEqual(np.count_nonzero(wood), 1)

    def test_invalid_command_and_repeat_are_rejected(self):
        with self.assertRaises(ValueError):
            command_to_action("craft magic")
        with self.assertRaises(ValueError):
            command_to_action("forward 1000")


if __name__ == "__main__":
    unittest.main()

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from pac_rpcm.sandbox import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    ORE,
    SAND,
    STONE,
    WOOD,
    VISION_HORIZONTAL_DEGREES,
    LAYOUT_FAMILIES,
    VoxelSandbox,
    generate_dataset,
)


class VoxelSandboxTests(unittest.TestCase):
    def test_observation_and_action_schema_are_stable(self):
        world = VoxelSandbox(seed=11)
        observation = world.observe()
        self.assertEqual(observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertEqual(ACTION_SIZE, 12)
        self.assertTrue(np.isfinite(observation).all())
        self.assertTrue(np.all(observation >= -1.0))
        self.assertTrue(np.all(observation <= 1.0))

    def test_visual_field_is_exactly_eighty_degrees_wide(self):
        self.assertEqual(VISION_HORIZONTAL_DEGREES[0], -40.0)
        self.assertEqual(VISION_HORIZONTAL_DEGREES[-1], 40.0)
        self.assertEqual(VISION_HORIZONTAL_DEGREES[-1] - VISION_HORIZONTAL_DEGREES[0], 80.0)

    def test_raycast_stops_at_first_occluding_block(self):
        world = VoxelSandbox(seed=13)
        world.world[2, 2, 4] = STONE
        world.world[2, 2, 6] = ORE
        hit = world._raycast(0.0, 0.0, 8.0)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.block, STONE)
        self.assertEqual(hit.cell, (2, 2, 4))

    def test_each_ray_keeps_material_class_separate_from_distance(self):
        for material in (STONE, WOOD, SAND, ORE):
            world = VoxelSandbox(seed=19)
            world.world.fill(0)
            world.world[2, 2, 5] = material
            observation = world.observe()

            # The centre ray is the middle vertical row, straight ahead.
            ray_offset = 17 + 7 * 6
            material_flags = observation[ray_offset:ray_offset + 5]
            self.assertEqual(float(material_flags[material]), 1.0)
            self.assertEqual(float(np.sum(material_flags)), 1.0)
            self.assertGreater(float(observation[ray_offset + 5]), 0.0)
            self.assertLess(float(observation[ray_offset + 5]), 1.0)

    def test_no_hit_ray_uses_none_flag_and_maximum_distance(self):
        world = VoxelSandbox(seed=23)
        world.world.fill(0)
        observation = world.observe()
        ray_offset = 17 + 7 * 6
        self.assertEqual(float(observation[ray_offset]), 1.0)
        self.assertEqual(float(np.sum(observation[ray_offset:ray_offset + 5])), 1.0)
        self.assertEqual(float(observation[ray_offset + 5]), 1.0)

    def test_hidden_world_data_behind_a_wall_does_not_change_observation(self):
        first = VoxelSandbox(seed=29)
        second = VoxelSandbox(seed=29)
        first.world[:, 1:-1, 4] = STONE
        second.world[:, 1:-1, 4] = STONE
        second.world[2, 2, 6] = ORE
        np.testing.assert_array_equal(first.observe(), second.observe())

    def test_mining_uses_the_central_reticle_and_requires_multiple_ticks(self):
        world = VoxelSandbox(seed=31)
        world.world[2, 2, 4] = STONE
        action = np.zeros(ACTION_SIZE, dtype=np.float32)
        action[5] = 1.0
        for _ in range(7):
            world.step(action)
            self.assertEqual(int(world.world[2, 2, 4]), STONE)
        world.step(action)
        self.assertEqual(int(world.world[2, 2, 4]), 0)
        self.assertEqual(int(world.inventory[0]), 5)

    def test_placement_uses_the_face_hit_by_the_central_reticle(self):
        world = VoxelSandbox(seed=37)
        world.world[2, 2, 4] = STONE
        action = np.zeros(ACTION_SIZE, dtype=np.float32)
        action[6] = 1.0
        action[8] = 1.0
        world.step(action)
        self.assertEqual(int(world.world[2, 2, 3]), STONE)
        self.assertEqual(int(world.inventory[0]), 3)

    def test_same_seed_produces_same_world_and_observation(self):
        first = VoxelSandbox(seed=99)
        second = VoxelSandbox(seed=99)
        np.testing.assert_array_equal(first.world, second.world)
        np.testing.assert_array_equal(first.observe(), second.observe())

    def test_action_rejects_wrong_shape_and_non_finite_values(self):
        world = VoxelSandbox(seed=17)
        with self.assertRaises(ValueError):
            world.step(np.zeros(3, dtype=np.float32))
        bad = np.zeros(ACTION_SIZE, dtype=np.float32)
        bad[1] = np.nan
        with self.assertRaises(ValueError):
            world.step(bad)

    def test_layout_families_have_distinct_deterministic_geometry(self):
        worlds = {family: VoxelSandbox(seed=101, layout_family=family) for family in LAYOUT_FAMILIES}
        for family, world in worlds.items():
            self.assertEqual(world.layout_family, family)
            self.assertTrue(np.all(world.world[:, 0, :] == STONE))
            self.assertTrue(np.all(world.world[0, 1:, :] == STONE))
        signatures = {family: world.world.tobytes() for family, world in worlds.items()}
        self.assertEqual(len(set(signatures.values())), len(LAYOUT_FAMILIES))
        np.testing.assert_array_equal(
            worlds["maze"].world, VoxelSandbox(seed=101, layout_family="maze").world,
        )

    def test_unknown_layout_family_is_rejected(self):
        with self.assertRaises(ValueError):
            VoxelSandbox(seed=1, layout_family="not-a-layout")

    def test_dataset_is_versioned_and_has_aligned_transitions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sandbox.npz"
            result = generate_dataset(path, episodes=5, steps=5, seed=7,
                                      layout_families=("divider", "cross", "rooms"))
            self.assertEqual(result["episodes"], 5)
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data["observations"].shape, (5, 6, OBSERVATION_SIZE))
                self.assertEqual(data["actions"].shape, (5, 5, ACTION_SIZE))
                self.assertEqual(int(data["schema_version"][0]), 2)
                self.assertEqual(set(data["layout_families"].astype(str).tolist()),
                                 {"divider", "cross", "rooms"})


if __name__ == "__main__":
    unittest.main()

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
    curriculum_action,
    PLAYER_WALK_SPEED,
    PLAYER_SPRINT_SPEED,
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

    def test_camera_controls_change_yaw_and_pitch_independently(self):
        world = VoxelSandbox(seed=41, layout_family="open")
        action = np.zeros(ACTION_SIZE, dtype=np.float32)
        action[2] = 1.0
        action[3] = 1.0
        world.step(action)
        self.assertAlmostEqual(world.yaw, 0.12, places=5)
        self.assertAlmostEqual(world.pitch, 0.08, places=5)

    def test_walk_and_sprint_reach_player_baseline_speeds(self):
        world = VoxelSandbox(seed=42, width=64, height=12, depth=64, layout_family="open")
        world.world.fill(0)
        world.world[:, 0, :] = STONE
        world.position[:] = (32.5, 1.0, 12.5)
        walk = np.zeros(ACTION_SIZE, dtype=np.float32)
        walk[0] = 1.0
        for _ in range(40):
            world.step(walk)
        walk_speed = float(np.linalg.norm(world.velocity[[0, 2]]))
        self.assertAlmostEqual(walk_speed, PLAYER_WALK_SPEED, delta=0.005)

        sprint = walk.copy()
        sprint[11] = 1.0
        for _ in range(40):
            world.step(sprint)
        sprint_speed = float(np.linalg.norm(world.velocity[[0, 2]]))
        self.assertAlmostEqual(sprint_speed, PLAYER_SPRINT_SPEED, delta=0.005)
        self.assertAlmostEqual(sprint_speed / walk_speed, 1.3, delta=0.03)

    def test_diagonal_input_is_normalized_to_the_same_speed_cap(self):
        world = VoxelSandbox(seed=43, width=64, height=12, depth=64, layout_family="open")
        world.world.fill(0)
        world.world[:, 0, :] = STONE
        world.position[:] = (32.5, 1.0, 12.5)
        action = np.zeros(ACTION_SIZE, dtype=np.float32)
        action[0] = 1.0
        action[1] = 1.0
        for _ in range(40):
            world.step(action)
        speed = float(np.linalg.norm(world.velocity[[0, 2]]))
        self.assertAlmostEqual(speed, PLAYER_WALK_SPEED, delta=0.005)

    def test_jump_has_a_real_arc_and_returns_to_ground(self):
        world = VoxelSandbox(seed=44, layout_family="open")
        world.world.fill(0)
        world.world[:, 0, :] = STONE
        jump = np.zeros(ACTION_SIZE, dtype=np.float32)
        jump[4] = 1.0
        world.step(jump)
        heights = [float(world.position[1])]
        idle = np.zeros(ACTION_SIZE, dtype=np.float32)
        for _ in range(40):
            world.step(idle)
            heights.append(float(world.position[1]))
            if world.grounded:
                break
        self.assertGreater(max(heights), 1.8)
        self.assertTrue(world.grounded)
        self.assertAlmostEqual(float(world.position[1]), 1.0, places=4)

    def test_horizontal_inertia_decays_after_releasing_input(self):
        world = VoxelSandbox(seed=45, width=64, height=12, depth=64, layout_family="open")
        world.world.fill(0)
        world.world[:, 0, :] = STONE
        world.position[:] = (32.5, 1.0, 12.5)
        move = np.zeros(ACTION_SIZE, dtype=np.float32)
        move[0] = 1.0
        for _ in range(20):
            world.step(move)
        before = float(np.linalg.norm(world.velocity[[0, 2]]))
        idle = np.zeros(ACTION_SIZE, dtype=np.float32)
        for _ in range(4):
            world.step(idle)
        after = float(np.linalg.norm(world.velocity[[0, 2]]))
        self.assertGreater(before, after)
        self.assertGreater(after, 0.0)

    def test_body_collision_prevents_walking_through_a_wall(self):
        world = VoxelSandbox(seed=46, layout_family="open")
        world.world.fill(0)
        world.world[:, 0, :] = STONE
        world.world[1:5, 1:4, 4] = STONE
        move = np.zeros(ACTION_SIZE, dtype=np.float32)
        move[0] = 1.0
        for _ in range(50):
            world.step(move)
        self.assertLess(float(world.position[2]), 3.71)
        self.assertEqual(float(world.last_collision), 1.0)

    def test_curriculum_explicitly_covers_camera_jump_strafe_and_sprint(self):
        rng = np.random.default_rng(47)
        observation = VoxelSandbox(seed=47, layout_family="open").observe()
        actions = [curriculum_action(rng, observation, tick, 64) for tick in range(64)]
        matrix = np.stack(actions)
        self.assertTrue(np.any(matrix[:, 2] != 0.0))
        self.assertTrue(np.any(matrix[:, 3] != 0.0))
        self.assertTrue(np.any(matrix[:, 1] != 0.0))
        self.assertTrue(np.any(matrix[:, 4] > 0.5))
        self.assertTrue(np.any(matrix[:, 11] > 0.5))
        self.assertLessEqual(float(np.max(np.linalg.norm(matrix[:, 0:2], axis=1))), 1.0 + 1e-6)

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

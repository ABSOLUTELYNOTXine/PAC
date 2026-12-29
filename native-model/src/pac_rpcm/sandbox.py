from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


OBSERVATION_SIZE = 128
ACTION_SIZE = 12
SCHEMA_VERSION = 2
LAYOUT_FAMILIES = ("divider", "cross", "rooms", "maze", "open", "stairs", "parkour", "low-ceiling", "narrow")

# Survival-player movement envelope in blocks per 20 Hz simulation tick.
# 0.21585 b/t is the 4.317 b/s vanilla walk baseline; sprint is 1.3x.
PLAYER_WALK_SPEED = 0.21585
PLAYER_SPRINT_SPEED = PLAYER_WALK_SPEED * 1.3
PLAYER_JUMP_VELOCITY = 0.42
PLAYER_GRAVITY = 0.08
PLAYER_GROUND_FRICTION = 0.546
PLAYER_AIR_FRICTION = 0.91
PLAYER_STEP_HEIGHT = 0.6
PLAYER_BODY_RADIUS = 0.30
PLAYER_BODY_HEIGHT = 1.80
PLAYER_EYE_HEIGHT = 1.62
VISION_HORIZONTAL_DEGREES = (-40.0, -20.0, 0.0, 20.0, 40.0)
VISION_VERTICAL_DEGREES = (-10.0, 0.0, 10.0)
VISION_RANGE = 10.0
BLOCK_REACH = 4.5
RAY_STEP = 0.05

AIR = 0
STONE = 1
WOOD = 2
SAND = 3
ORE = 4

FACE_NORMALS = (
    (-1, 0, 0),  # west
    (1, 0, 0),   # east
    (0, -1, 0),  # down
    (0, 1, 0),   # up
    (0, 0, -1),  # north
    (0, 0, 1),   # south
)
MATERIAL_TO_SLOT = {STONE: 0, ORE: 0, WOOD: 1, SAND: 2}
SLOT_TO_BLOCK = (STONE, WOOD, SAND)
MATERIAL_HARDNESS = {STONE: 8, WOOD: 5, SAND: 2, ORE: 12}


@dataclass(frozen=True)
class RayHit:
    block: int
    distance: float
    cell: tuple[int, int, int]
    face: int


class VoxelSandbox:
    """Small headless 3D voxel world with player-like perception constraints.

    Cognition receives only the 128-feature sensory packet. The generator and
    collision system retain the full world array, but the observation method
    never exposes unseen cells or hidden entities.
    """

    def __init__(
        self, seed: int = 1, width: int = 24, height: int = 10, depth: int = 24,
        layout_family: str = "divider",
    ):
        if min(width, height, depth) < 8:
            raise ValueError("sandbox dimensions must be at least 8 blocks")
        if layout_family not in LAYOUT_FAMILIES:
            raise ValueError(f"unknown layout family {layout_family!r}; expected one of {LAYOUT_FAMILIES}")
        self.seed = int(seed)
        self.width, self.height, self.depth = int(width), int(height), int(depth)
        self.layout_family = layout_family
        self.rng = np.random.default_rng(self.seed)
        self.world = np.zeros((self.width, self.height, self.depth), dtype=np.uint8)
        self._generate_world()

        self.position = np.array([2.5, 1.0, 2.5], dtype=np.float32)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.yaw = 0.0
        self.pitch = 0.0
        self.grounded = True
        self.health = 1.0
        self.hunger = 1.0
        self.inventory = np.array([4, 2, 1], dtype=np.int32)
        self.selected_slot = 0
        self.mining_cell: tuple[int, int, int] | None = None
        self.mining_progress = 0
        self.tick = 0
        self.last_mined = 0.0
        self.last_placed = 0.0
        self.last_collision = 0.0
        self.last_used = 0.0

    def _generate_world(self) -> None:
        self.world[:, 0, :] = STONE
        self.world[0, 1:, :] = STONE
        self.world[-1, 1:, :] = STONE
        self.world[:, 1:, 0] = STONE
        self.world[:, 1:, -1] = STONE

        # Each family changes map topology, not just the resource random seed.
        if self.layout_family == "divider":
            self.world[8, 1:4, 3:min(20, self.depth - 1)] = STONE
            self.world[8, 1:4, 10:13] = AIR
        elif self.layout_family == "cross":
            x_mid, z_mid = self.width // 2, self.depth // 2
            self.world[x_mid, 1:4, 2:self.depth - 2] = STONE
            self.world[x_mid, 1:4, z_mid - 1:z_mid + 2] = AIR
            self.world[2:self.width - 2, 1:4, z_mid] = STONE
            self.world[x_mid - 1:x_mid + 2, 1:4, z_mid] = AIR
        elif self.layout_family == "rooms":
            for x in (self.width // 3, (2 * self.width) // 3):
                self.world[x, 1:4, 2:self.depth - 2] = STONE
                gap = int(self.rng.integers(3, self.depth - 4))
                self.world[x, 1:4, gap:gap + 2] = AIR
            for z in (self.depth // 3, (2 * self.depth) // 3):
                self.world[2:self.width - 2, 1:4, z] = STONE
                gap = int(self.rng.integers(3, self.width - 4))
                self.world[gap:gap + 2, 1:4, z] = AIR
        elif self.layout_family == "maze":
            # Alternating openings form a connected, winding corridor system.
            for index, x in enumerate(range(5, self.width - 3, 4)):
                self.world[x, 1:4, 2:self.depth - 2] = STONE
                gap = 3 + ((index * 7 + self.seed) % max(2, self.depth - 7))
                self.world[x, 1:4, gap:min(gap + 2, self.depth - 2)] = AIR
            for index, z in enumerate(range(7, self.depth - 3, 6)):
                x_start = 3 if index % 2 == 0 else self.width // 2
                x_end = self.width // 2 if index % 2 == 0 else self.width - 2
                self.world[x_start:x_end, 1:4, z] = STONE
                opening = max(x_start + 1, x_end - 3) if index % 2 == 0 else x_start + 1
                self.world[opening:opening + 2, 1:4, z] = AIR
        elif self.layout_family == "stairs":
            # Ascending and descending block steps require camera pitch, jumps,
            # grounded recovery and repeated collision checks.
            for index, z in enumerate(range(7, min(self.depth - 2, 19))):
                height = 1 + min(2, index // 3)
                self.world[2:5, 1:height + 1, z] = STONE
            for index, z in enumerate(range(19, min(self.depth - 2, 25))):
                height = max(0, 2 - index // 2)
                if height:
                    self.world[2:5, 1:height + 1, z] = STONE
        elif self.layout_family == "parkour":
            # Short floor gaps and separated landing islands create jump timing
            # examples. The world boundary remains solid and finite.
            for start in (8, 13, 18):
                end = min(start + 2, self.depth - 2)
                # Raised one-block platforms contain real gaps, while the
                # continuous base floor below remains available for recovery.
                self.world[2:6, 1, max(3, start - 2):end + 2] = STONE
                self.world[2:6, 1, start:end] = AIR
                island = min(end + 1, self.depth - 3)
                self.world[2:6, 1, island:island + 2] = STONE
        elif self.layout_family == "low-ceiling":
            # Low overhead blocks require the agent to stop jumping and keep its
            # view/body clearance in mind while moving through a narrow tunnel.
            self.world[2:7, 3, 6:min(19, self.depth - 2)] = STONE
            self.world[2:7, 2, 6:min(19, self.depth - 2)] = STONE
            self.world[4, 2:4, 6:min(19, self.depth - 2)] = AIR
        elif self.layout_family == "narrow":
            # One-block-wide turns and corridors test body width and cornering.
            self.world[4, 1:4, 2:self.depth - 2] = STONE
            self.world[5, 1:4, 2:self.depth - 2] = STONE
            self.world[4, 1:4, 8:11] = AIR
            self.world[5, 1:4, 14:17] = AIR
        # "open" deliberately has only boundary walls and resource patches.

        # Structured but seed-varied resource/material patches.
        for _ in range(10):
            x = int(self.rng.integers(3, self.width - 3))
            z = int(self.rng.integers(3, self.depth - 3))
            if abs(x - 2) + abs(z - 2) < 5 or x == 8:
                continue
            material = int(self.rng.choice([STONE, WOOD, SAND, ORE], p=[0.35, 0.25, 0.25, 0.15]))
            height = int(self.rng.integers(1, 4))
            for y in range(1, min(height + 1, self.height - 1)):
                if self.world[x, y, z] == AIR:
                    self.world[x, y, z] = material

        # Fixed landmarks make the initial state reproducible and comparable.
        for x, z, material in (
            (5, 2, WOOD), (5, 3, WOOD), (5, 4, WOOD),
            (6, 4, SAND), (7, 4, SAND), (11, 7, ORE),
            (12, 7, ORE), (15, 5, STONE), (16, 5, STONE),
        ):
            if x < self.width - 1 and z < self.depth - 1:
                self.world[x, 1, z] = material

    @staticmethod
    def _look_vector(yaw: float, pitch: float) -> np.ndarray:
        cp = np.cos(pitch)
        return np.array(
            [-np.sin(yaw) * cp, np.sin(pitch), np.cos(yaw) * cp],
            dtype=np.float32,
        )

    def _raycast(self, yaw: float, pitch: float, reach: float) -> RayHit | None:
        origin = self.position + np.array([0.0, PLAYER_EYE_HEIGHT, 0.0], dtype=np.float32)
        direction = self._look_vector(yaw, pitch)
        previous = np.floor(origin).astype(int)

        steps = int(np.ceil(reach / RAY_STEP))
        for step in range(1, steps + 1):
            distance = min(step * RAY_STEP, reach)
            point = origin + direction * distance
            cell = np.floor(point).astype(int)
            x, y, z = (int(cell[0]), int(cell[1]), int(cell[2]))

            if x < 0 or x >= self.width or y < 0 or y >= self.height or z < 0 or z >= self.depth:
                return RayHit(STONE, distance, (x, y, z), self._entry_face(previous, cell, direction))

            material = int(self.world[x, y, z])
            if material != AIR:
                return RayHit(
                    material,
                    distance,
                    (x, y, z),
                    self._entry_face(previous, cell, direction),
                )
            previous = cell

        return None

    @staticmethod
    def _entry_face(previous: np.ndarray, cell: np.ndarray, direction: np.ndarray) -> int:
        changed = np.flatnonzero(previous != cell)
        if changed.size == 0:
            axis = int(np.argmax(np.abs(direction)))
        else:
            axis = int(changed[0])
        sign = direction[axis]
        if axis == 0:
            return 0 if sign > 0 else 1
        if axis == 1:
            return 2 if sign > 0 else 3
        return 4 if sign > 0 else 5

    def observe(self) -> np.ndarray:
        """Return only current proprioception, visual rays, reticle and local cues."""
        observation = np.zeros(OBSERVATION_SIZE, dtype=np.float32)

        # 0..16: proprioception and the subject's own inventory/body state.
        observation[0:3] = (
            self.position[0] / max(1, self.width - 1) * 2.0 - 1.0,
            self.position[1] / max(1, self.height - 1) * 2.0 - 1.0,
            self.position[2] / max(1, self.depth - 1) * 2.0 - 1.0,
        )
        observation[3:6] = np.clip(self.velocity / 0.5, -1.0, 1.0)
        observation[6] = np.sin(self.yaw)
        observation[7] = np.cos(self.yaw)
        observation[8] = np.sin(self.pitch)
        observation[9] = np.cos(self.pitch)
        observation[10] = float(self.grounded)
        observation[11] = self.health
        observation[12] = self.hunger
        observation[13:16] = np.clip(self.inventory / 64.0, 0.0, 1.0)
        observation[16] = self.selected_slot / 2.0 * 2.0 - 1.0

        # 17..106: fifteen visual rays, all within the subject's 80-degree field.
        ray_index = 0
        centre_hit: RayHit | None = None
        for vertical in VISION_VERTICAL_DEGREES:
            for horizontal in VISION_HORIZONTAL_DEGREES:
                hit = self._raycast(
                    self.yaw + np.deg2rad(horizontal),
                    self.pitch + np.deg2rad(vertical),
                    VISION_RANGE,
                )
                offset = 17 + ray_index * 6
                if hit is None:
                    observation[offset] = 1.0  # no surface in range
                    observation[offset + 5] = 1.0
                else:
                    material_index = min(max(hit.block, 0), 4)
                    # v2: five material flags are independent from distance.
                    # In v1 the ORE class shared offset+5 and was overwritten here.
                    observation[offset + material_index] = 1.0
                    observation[offset + 5] = min(1.0, hit.distance / VISION_RANGE)
                if horizontal == 0.0 and vertical == 0.0:
                    centre_hit = hit
                ray_index += 1

        # 107..116: central reticle target, face and a few visible properties.
        if centre_hit is not None and centre_hit.distance <= BLOCK_REACH:
            observation[107] = 1.0
            observation[108] = centre_hit.distance / BLOCK_REACH
            observation[109 + centre_hit.face] = 1.0
            observation[115] = float(centre_hit.block in (WOOD, SAND))
            observation[116] = float(centre_hit.block == ORE)

        # 117..127: local action feedback. No remote/world-wide facts are exposed.
        observation[117] = self.last_mined
        observation[118] = self.last_placed
        observation[119] = self.last_collision
        observation[120] = self.last_used
        observation[121] = self.mining_progress / 12.0
        observation[122] = float(self.mining_cell is not None)
        observation[123] = float(self.tick % 20) / 19.0
        observation[124] = float(self.grounded)
        observation[125] = float(np.linalg.norm(self.velocity) > 0.01)
        observation[126] = min(1.0, float(self.inventory.sum()) / 64.0)
        observation[127] = 1.0  # sensor packet is valid
        return observation

    def _collides(self, position: np.ndarray) -> bool:
        radius = PLAYER_BODY_RADIUS
        min_x = int(np.floor(position[0] - radius))
        max_x = int(np.floor(position[0] + radius))
        min_z = int(np.floor(position[2] - radius))
        max_z = int(np.floor(position[2] + radius))
        min_y = int(np.floor(position[1] + 1.0e-4))
        max_y = int(np.floor(position[1] + PLAYER_BODY_HEIGHT - 1.0e-4))

        for x in range(min_x, max_x + 1):
            for z in range(min_z, max_z + 1):
                for y in range(min_y, max_y + 1):
                    if x < 0 or x >= self.width or y < 0 or y >= self.height or z < 0 or z >= self.depth:
                        return True
                    if self.world[x, y, z] != AIR:
                        return True
        return False

    def _move_horizontal_axis(self, axis: int, delta: float, was_grounded: bool) -> None:
        if abs(delta) < 1.0e-8:
            return
        candidate = self.position.copy()
        candidate[axis] += delta
        if not self._collides(candidate):
            self.position[axis] = candidate[axis]
            return

        # Minecraft players have a 0.6-block step-height allowance. This permits
        # slabs and small ledges, never a full one-block wall.
        if was_grounded:
            stepped = self.position.copy()
            stepped[1] += PLAYER_STEP_HEIGHT
            stepped[axis] += delta
            if not self._collides(stepped):
                self.position[:] = stepped
                self.grounded = False
                return

        self.velocity[axis] = 0.0
        self.last_collision = 1.0

    def _apply_movement(self, action: np.ndarray) -> None:
        was_grounded = self.grounded
        sprinting = action[11] > 0.5
        max_speed = PLAYER_SPRINT_SPEED if sprinting else PLAYER_WALK_SPEED
        forward = np.array([-np.sin(self.yaw), 0.0, np.cos(self.yaw)], dtype=np.float32)
        right = np.array([np.cos(self.yaw), 0.0, np.sin(self.yaw)], dtype=np.float32)
        wish = forward * float(action[0]) + right * float(action[1])
        wish_length = float(np.linalg.norm(wish))
        if wish_length > 1.0:
            wish /= wish_length
        elif wish_length > 1.0e-8:
            wish /= max(1.0, wish_length)

        friction = PLAYER_GROUND_FRICTION if was_grounded else PLAYER_AIR_FRICTION
        acceleration = max_speed * (1.0 - friction)
        if not was_grounded:
            acceleration *= 0.28  # limited air steering, as in player movement
        self.velocity[0] = self.velocity[0] * friction + wish[0] * acceleration
        self.velocity[2] = self.velocity[2] * friction + wish[2] * acceleration
        horizontal_speed = float(np.linalg.norm(self.velocity[[0, 2]]))
        if horizontal_speed > max_speed:
            self.velocity[[0, 2]] *= max_speed / horizontal_speed

        self.last_collision = 0.0
        self._move_horizontal_axis(0, float(self.velocity[0]), was_grounded)
        self._move_horizontal_axis(2, float(self.velocity[2]), was_grounded)

        jump_started = action[4] > 0.5 and self.grounded
        if jump_started:
            self.velocity[1] = PLAYER_JUMP_VELOCITY
            self.grounded = False

        # A grounded, non-jumping body does not accumulate a fake floor
        # collision every tick. Airborne bodies receive gravity and vertical
        # drag; the collision solver resolves ceilings and landing.
        if not self.grounded:
            self.velocity[1] = max(-0.5, (float(self.velocity[1]) - PLAYER_GRAVITY) * 0.98)
            candidate_y = self.position.copy()
            candidate_y[1] += self.velocity[1]
            if self._collides(candidate_y):
                if self.velocity[1] < 0.0:
                    # Snap the player's feet to the top of the supporting block.
                    # Without this, a grounded actor floats at the previous
                    # sub-tick height (for example y=1.075) after collision.
                    self.position[1] = float(np.floor(self.position[1] - 1.0e-4))
                    self.grounded = True
                self.last_collision = 1.0
                self.velocity[1] = 0.0
            else:
                self.position[1] = candidate_y[1]
                self.grounded = False

        if self.position[1] <= 1.0:
            self.position[1] = 1.0
            self.velocity[1] = 0.0
            self.grounded = True

    def _mine(self) -> None:
        hit = self._raycast(self.yaw, self.pitch, BLOCK_REACH)
        if hit is None:
            self.mining_cell = None
            self.mining_progress = 0
            return

        cell = hit.cell
        if cell[0] < 0 or cell[0] >= self.width or cell[1] < 0 or cell[1] >= self.height:
            return
        if cell[2] < 0 or cell[2] >= self.depth:
            return

        if self.mining_cell != cell:
            self.mining_cell = cell
            self.mining_progress = 0
        self.mining_progress += 1
        hardness = MATERIAL_HARDNESS.get(int(self.world[cell]), 8)

        if self.mining_progress >= hardness:
            material = int(self.world[cell])
            self.world[cell] = AIR
            slot = MATERIAL_TO_SLOT.get(material)
            if slot is not None:
                self.inventory[slot] = min(64, self.inventory[slot] + 1)
            self.last_mined = 1.0
            self.mining_cell = None
            self.mining_progress = 0
        else:
            self.last_mined = 0.0

    def _can_place(self, cell: tuple[int, int, int]) -> bool:
        x, y, z = cell
        if x <= 0 or x >= self.width - 1 or y <= 0 or y >= self.height - 1 or z <= 0 or z >= self.depth - 1:
            return False
        if self.world[x, y, z] != AIR:
            return False
        centre = np.array([x + 0.5, y + 0.5, z + 0.5], dtype=np.float32)
        return not (
            abs(centre[0] - self.position[0]) < 0.75
            and abs(centre[2] - self.position[2]) < 0.75
            and centre[1] >= self.position[1]
            and centre[1] <= self.position[1] + 1.8
        )

    def _place(self) -> None:
        hit = self._raycast(self.yaw, self.pitch, BLOCK_REACH)
        if hit is None or hit.distance > BLOCK_REACH:
            return
        material = SLOT_TO_BLOCK[self.selected_slot]
        if self.inventory[self.selected_slot] <= 0:
            return
        normal = FACE_NORMALS[hit.face]
        cell = (
            hit.cell[0] + normal[0],
            hit.cell[1] + normal[1],
            hit.cell[2] + normal[2],
        )
        if not self._can_place(cell):
            return
        self.world[cell] = material
        self.inventory[self.selected_slot] -= 1
        self.last_placed = 1.0

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply one action interval and return the next sensory observation."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (ACTION_SIZE,):
            raise ValueError(f"action must have shape ({ACTION_SIZE},)")
        if not np.isfinite(action).all():
            raise ValueError("action contains NaN or infinite values")
        action = np.clip(action, -1.0, 1.0)

        self.last_mined = 0.0
        self.last_placed = 0.0
        self.last_used = 0.0

        self.yaw = float((self.yaw + action[2] * 0.12) % (2.0 * np.pi))
        self.pitch = float(np.clip(self.pitch + action[3] * 0.08, -1.2, 1.2))

        for slot_index in range(3):
            if action[8 + slot_index] > 0.5:
                self.selected_slot = slot_index
                break

        self._apply_movement(action)
        if action[5] > 0.5:
            self._mine()
        else:
            self.mining_cell = None
            self.mining_progress = max(0, self.mining_progress - 1)
        if action[6] > 0.5:
            self._place()
        if action[7] > 0.5:
            self.last_used = float(self._raycast(self.yaw, self.pitch, BLOCK_REACH) is not None)

        self.tick += 1
        if self.tick % 200 == 0:
            self.hunger = max(0.0, self.hunger - 0.01)
        return self.observe()


def exploration_action(rng: np.random.Generator, observation: np.ndarray) -> np.ndarray:
    """A deliberately simple data-collection policy using only observed features."""
    action = np.zeros(ACTION_SIZE, dtype=np.float32)
    aim = observation[107:117]
    inventory = observation[13:16]

    if rng.random() < 0.20:
        action[2] = float(rng.choice([-1.0, 1.0]))
    if rng.random() < 0.08:
        action[3] = float(rng.choice([-0.5, 0.5]))
    action[0] = float(rng.choice([0.0, 0.0, 0.7, -0.3]))
    action[1] = float(rng.choice([0.0, 0.0, 0.5, -0.5]))
    action[11] = float(rng.random() < 0.08)
    action[4] = float(rng.random() < 0.04)

    if aim[0] > 0.5 and aim[1] <= 1.0:
        action[5] = float(rng.random() < 0.38)
        selected = int(np.argmax(inventory))
        action[8 + selected] = 1.0
        if inventory[selected] > 0.02 and rng.random() < 0.04:
            action[6] = 1.0
    else:
        action[2] = float(rng.choice([-1.0, 1.0]))
    return action


def curriculum_action(
    rng: np.random.Generator, observation: np.ndarray, tick: int, episode_steps: int
) -> np.ndarray:
    """Curriculum sampler covering locomotion, camera control and interactions.

    The phase schedule guarantees that every trajectory contains controlled
    movement primitives; the stochastic policy still contributes exploration.
    """
    action = exploration_action(rng, observation)
    phase_length = max(4, episode_steps // 8)
    phase = (tick // phase_length) % 8
    if phase in (0, 1):  # ordinary forward walking and acceleration
        action[:] = 0.0
        action[0] = 1.0
    elif phase == 2:  # lateral locomotion and diagonal normalization
        action[:] = 0.0
        action[0] = 0.65
        action[1] = float(rng.choice((-1.0, 1.0)))
    elif phase == 3:  # sustained sprint
        action[:] = 0.0
        action[0] = 1.0
        action[11] = 1.0
    elif phase == 4:  # sprint-jump sequence
        action[:] = 0.0
        action[0] = 1.0
        action[11] = 1.0
        action[4] = float(tick % phase_length == 0)
    elif phase == 5:  # camera yaw sweep
        action[:] = 0.0
        action[2] = float(rng.choice((-0.8, 0.8)))
    elif phase == 6:  # camera pitch and combined look/move control
        action[:] = 0.0
        action[0] = 0.35
        action[3] = float(rng.choice((-0.6, 0.6)))
    # Phase 7 retains the perception-conditioned exploratory interaction policy.
    horizontal_length = float(np.linalg.norm(action[0:2]))
    if horizontal_length > 1.0:
        action[0:2] /= horizontal_length
    return action


def generate_dataset(
    output_path: Path,
    episodes: int = 48,
    steps: int = 64,
    seed: int = 23,
    layout_families: tuple[str, ...] = ("divider",),
) -> dict[str, int | str]:
    """Generate perspective-limited trajectories across explicit map families."""
    if episodes < 2 or steps < 2:
        raise ValueError("dataset generation needs at least 2 episodes and 2 steps")
    if not layout_families or any(family not in LAYOUT_FAMILIES for family in layout_families):
        raise ValueError(f"layout_families must contain known families from {LAYOUT_FAMILIES}")

    observations = np.zeros((episodes, steps + 1, OBSERVATION_SIZE), dtype=np.float32)
    actions = np.zeros((episodes, steps, ACTION_SIZE), dtype=np.float32)
    episode_layouts = np.asarray(
        [layout_families[index % len(layout_families)] for index in range(episodes)],
        dtype="U16",
    )
    np.random.default_rng(seed ^ 0x5A17).shuffle(episode_layouts)

    for episode in range(episodes):
        world = VoxelSandbox(seed=seed + episode, layout_family=str(episode_layouts[episode]))
        current = world.observe()
        observations[episode, 0] = current
        policy_rng = np.random.default_rng(seed * 1009 + episode)
        for tick in range(steps):
            action = curriculum_action(policy_rng, current, tick, steps)
            next_observation = world.step(action)
            actions[episode, tick] = action
            observations[episode, tick + 1] = next_observation
            current = next_observation

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        observations=observations,
        actions=actions,
        schema_version=np.array([SCHEMA_VERSION], dtype=np.int32),
        layout_families=episode_layouts,
    )
    return {
        "episodes": episodes,
        "steps_per_episode": steps,
        "observation_size": OBSERVATION_SIZE,
        "action_size": ACTION_SIZE,
        "schema_version": SCHEMA_VERSION,
        "output": str(output_path),
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PAC perspective-limited voxel sandbox trajectories")
    parser.add_argument("--output", type=Path, default=Path("data/sandbox_experience.npz"))
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUT_FAMILIES, default=["divider"])
    args = parser.parse_args(argv)
    summary = generate_dataset(args.output, args.episodes, args.steps, args.seed, tuple(args.layouts))
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

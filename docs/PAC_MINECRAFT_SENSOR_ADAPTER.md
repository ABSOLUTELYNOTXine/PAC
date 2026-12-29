# PAC Minecraft sensory adapter — schema v2

## Status

The Forge mod has a live observation adapter that emits the 128-value PAC Lab schema-v2 packet from each living subject using its own body, 41-slot inventory/equipment state, selected hotbar slot and fifteen local block rays. The entity tick coordinator captures this packet together with the previous executed motor trace and submits one asynchronous ONNX step per subject when the previous step has completed. Recurrent and associative state is committed back to the same live subject UUID on the server thread.

The 12-value motor/action trace records actual forward/backward and strafe MoveControl targets, measured head yaw/pitch, a vanilla jump reflex for a visible low obstacle, selected hotbar state for the first three schema-v2 choices, and sprint. Mining, placing and item-use channels remain zero. PACBrain inference updates private predictive state, but its outputs still do not choose or execute movement or interactions; the Java intention controller owns those decisions.

## Sensory packet layout

The packet uses the exact feature ranges defined by `native-model/src/pac_rpcm/sandbox.py` and `docs/PAC_BRAIN_ARCHITECTURE.md`:

| Range | Features | Minecraft source |
|---|---|---|
| 0–2 | Position | Per-subject, per-dimension local anchor, normalized by 12 blocks and clamped to [-1, 1] |
| 3–5 | Velocity | Own entity delta movement divided by 0.5 and clamped |
| 6–9 | Yaw/pitch | Sine and cosine of head yaw and pitch; Minecraft pitch sign is inverted to match PAC Lab |
| 10 | Grounded | Own entity on-ground state |
| 11 | Health | Current health divided by max health |
| 12 | Hunger | Fixed 1.0 for now. PathfinderMob has no food/saturation field, and PAC Lab training episodes start at full hunger and last only 64 ticks |
| 13–15 | Material inventory | Own carried storage counts for stone/ore, wood and sand, summed across the main 36 slots and normalized by 64 |
| 16 | Selected hotbar slot | Actual selected slot, mapped from 0..8 to [-1, 1] |
| 17–106 | 15 visual rays | 3 vertical offsets (-10/0/+10) × 5 horizontal offsets (-40/-20/0/+20/+40); each ray is five material flags plus normalized distance |
| 107–116 | Central reticle | Central 4.5-block outline ray, normalized hit distance, face one-hot, wood/sand flag, ore flag |
| 117–122 | Action feedback | Mining/placement/use/progress placeholders remain zero until those body actions are implemented; collision uses current physical collision flags |
| 123 | Local clock | Minecraft game-time tick modulo 20, normalized |
| 124–125 | Movement | Grounded and nontrivial own-body velocity flags |
| 126 | Inventory total | Total carried item count divided by 64 and clamped |
| 127 | Validity | 1.0 when the server-side observation was successfully captured |

### Visual ray contract

Ray order is vertical-major, then horizontal:
1. pitch offset -10 degrees, yaw offsets -40, -20, 0, +20, +40;
2. pitch offset 0 degrees, same yaw offsets;
3. pitch offset +10 degrees, same yaw offsets.

Each ray contains mutually exclusive one-hot material channels:
- 0: no hit / air;
- 1: stone-like block;
- 2: wood (logs or planks);
- 3: sand;
- 4: ore;
- 5: normalized hit distance in [0, 1].

The material mapping is intentionally coarse. All non-ore, non-wood, non-sand collidable blocks are currently represented as the stone-like class. Ore blocks use the vanilla ore tags. Rays use only the current dimension and clip from the subject's eye position; no remote chunk scan or entity enumeration occurs.

### Reticle contract

The central reticle uses the same head yaw/pitch and a 4.5-block outline ray. Face indices match PAC Lab exactly:
- WEST 0, EAST 1, DOWN 2, UP 3, NORTH 4, SOUTH 5.

A miss produces zeroed target channels. A hit records distance/4.5, face, a wood-or-sand flag and an ore flag.

## Domain differences that remain explicit

PAC Lab uses small bounded voxel maps. Minecraft does not have a finite world boundary. To avoid feeding absolute world coordinates, the adapter stores a first-observation origin for each subject and dimension in the entity's persistent NBT data. Position features are relative to that origin and saturate outside +/-12 blocks. This is a deliberate domain transform, not a claim that Minecraft coordinates are identical to the training simulator.

The sandbox has a hunger variable and selected inventory slot. The live body now has a persistent nine-slot hotbar and selected slot, so feature 16 records the real selected index. The PathfinderMob body still has no food/saturation system, so feature 12 remains fixed at full hunger. This placeholder must be replaced or removed before long-horizon survival control is evaluated.

Mining, placing and item-use feedback remain zero because those actions are not implemented by the current PACSubjectEntity body. Collision/ground/motion features are populated from the actual entity. Do not treat placeholder action channels as observed successes.

## Motor packet

The PACMinecraftActionAdapter stores the real world-space target passed to MoveControl, then seals it after the next vanilla entity tick as the action that produced the following observation. It projects the target into the actual post-turn head-yaw basis, matching PAC Lab's execution order (turn first, movement second):
- channel 0: forward/backward projection;
- channel 1: left/right strafe projection;
- channel 2: measured head-yaw change, scaled to PAC Lab's 0.12-radian action step;
- channel 3: measured head-pitch change, sign-adjusted and scaled to PAC Lab's 0.08-radian action step;
- channel 4: a real vanilla jump issued by the visible-obstacle reflex;
- channels 5–7: mining, placement and item use, still unimplemented and zero;
- channels 8–10: one-hot trace of the selected hotbar slot, but schema v2 can distinguish only slots 0–2;
- channel 11: sprint request.

The directional projections are calculated against the subject's current head-yaw basis and normalized to [-1, 1]. Rotation channels use actual head orientation deltas after vanilla entity ticking. The jump reflex requires a visible obstacle in the path, a climbable rise above step height and a collision-free landing volume; it does not plan jumps through unseen terrain. Stopping the motor clears pending movement and sprint output. This is a partial encoder, not full player motor parity or model-driven action selection.

## Remaining integration work

1. Implement human-paced mining, block placement and item-use commands with central-reticle, reach, collision and inventory validation.
2. Expand hotbar selection beyond the first three encoded slots, or move to a revised action schema and retrain.
3. Replace the fixed hunger placeholder with real individual survival state.
4. Collect live Minecraft trajectories and evaluate the gap between the richer PAC Lab movement model and actual Forge physics.
5. Add goal-conditioned action selection only after model predictions improve held-out live task performance and every proposed action is validated on the server thread.

A working observation adapter is a data-transport milestone. It does not by itself make PACBrain an autonomous Minecraft agent.

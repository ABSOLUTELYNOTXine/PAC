# PAC Minecraft sensory adapter — schema v2

## Status

The Forge mod now has an observation adapter that emits the 128-value PAC Lab schema v2 layout from a live PAC subject. It uses the subject's own body, its 36-slot inventory and fifteen local block rays. The adapter is not yet scheduled from the entity tick and is not yet submitted to the ONNX service automatically.

The first 12-value motor/action adapter is now present for the movement commands that the Java controller actually issues: forward/backward, strafe and sprint. Turn/look, jump, mine, place, use and hotbar actions remain zero because the current body does not yet issue those commands. The live inference cadence and action-selection bridge are still disconnected, so PACBrain remains a diagnostic inference service and does not control movement or interactions.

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
| 13–15 | Material inventory | Own storage counts for stone/ore, wood and sand, normalized by 64 |
| 16 | Selected material | Fixed -1.0, the PAC Lab default of slot 0. The live body has no selected hotbar slot yet |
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

The sandbox also has a hunger variable and selected inventory slot. The current Forge PAC body has neither a food system nor a hotbar selector, so the adapter currently provides the same initial values used throughout PAC Lab's 64-tick training episodes: full hunger and selected slot zero. These channels must become real body state before long-horizon model control is evaluated.

Mining, placing and item-use feedback remain zero because those actions are not implemented by the current PACSubjectEntity body. Collision/ground/motion features are populated from the actual entity. Do not treat placeholder action channels as observed successes.

## Motor packet

The `PACMinecraftActionAdapter` stores the real world-space target passed to `MoveControl`, then seals it after the next vanilla entity tick as the action that produced the following observation. It projects the target into the actual post-turn head-yaw basis, matching PAC Lab's execution order (turn first, movement second):
- channel 0: forward/backward projection;
- channel 1: left/right strafe projection;
- channel 2: measured head-yaw change, scaled to PAC Lab's 0.12-radian action step;
- channel 3: measured head-pitch change, sign-adjusted and scaled to PAC Lab's 0.08-radian action step;
- channel 11: sprint request.

The directional projections are calculated against the subject's current head-yaw basis and normalized to [-1, 1]. Rotation channels use actual head orientation deltas after vanilla entity ticking. Stopping the motor clears pending movement and sprint output. Channels 4–10 remain zero until jump, mining, placement, use and hotbar commands exist. This is deliberately a partial encoder, not full player motor parity.

## Remaining integration work

1. Add real jump, mine, place, use and hotbar commands before assigning those motor channels.
2. Replace the hunger/selected-slot placeholders with real individual body state, or retrain the model on a revised schema.
3. Define an observation/action cadence so each model step receives the observation that follows the action it is paired with.
4. Submit observation, last executed motor action and that subject's private NBT recurrent state to the asynchronous ONNX worker.
5. Return to the server thread, reject stale results, commit only to the originating live subject UUID, and validate any proposed action against current perception, collision, reach and inventory.
6. Collect live Minecraft trajectories and evaluate calibration/transfer before allowing PACBrain outputs to influence the Java intention controller.

A working observation adapter is a data-transport milestone. It does not by itself make PACBrain an autonomous Minecraft agent.

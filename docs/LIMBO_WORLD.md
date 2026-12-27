# Limbo world and post-death continuity

## Intended experience

Death in the ordinary Minecraft world is irreversible. A subject never respawns into the living world and never returns to its previous tribe as a living duplicate.

However, the user's Limbo concept is a continuing afterlife space, not a frozen archive. A subject transferred there keeps its identity, autobiographical memory and cognitive continuity. It can move, observe, speak to other Limbo residents and continue its own internal activity. It cannot re-enter the ordinary world.

This distinction must remain explicit:

- Living-world life has ended: no return, no respawn, no replacement body.
- Limbo continuity remains active: cognition and local interaction continue inside Limbo.
- A subject in Limbo is not treated as a living member of its former tribe for ordinary-world social presence.
- Other living subjects learn of the death only through their own observation, conversation, or later evidence. There is no global omniscient "whole tribe died" message.

## Floor construction

- One bedrock layer directly beneath the floor.
- White concrete is the visible walking surface.
- Subjects arrive just above the concrete floor, not at the old arbitrary Y=64 void coordinate.
- Keep the dimension safe from falling into an endless void.

## Bounded liminal environment

The first Limbo should be deliberately small. Recommended prototype boundary: approximately 128 x 128 blocks, with a dimension-local world border.

The environment can contain a small set of connected, uncanny spaces rather than a giant procedural world:
- A central empty hall.
- A few short corridors and side rooms.
- Repeated or subtly mismatched doors and room layouts.
- Sparse light sources and quiet ambient sound.
- A handful of visual landmarks so subjects can form spatial memories.

The generation must be deterministic from the world seed and bounded. No endless maze, massive terrain generator, random block spam, or large structure catalogue in the first version.

## Current implementation gap

The current prototype is not yet compliant with this design: PACDimensions.transferTerminalShell disables mob AI, gravity and movement, and the current Limbo flat generator has no floor layers. Those are scaffolding choices that must be replaced before the dimension is considered implemented.

The replacement must preserve the no-return/no-respawn invariant while allowing cognitive and physical activity in Limbo. The terminal flag must distinguish "cannot return to the living world" from "cannot think or act at all".

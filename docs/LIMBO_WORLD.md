# Limbo world and post-death continuity

## Intended experience

Death in the ordinary Minecraft world is irreversible. A subject never respawns into the living world and never returns to its previous tribe as a living duplicate.

Limbo is a continuing afterlife space, not a frozen archive. A subject transferred there keeps its identity, autobiographical memory and cognitive continuity. It can move, observe, speak to other Limbo residents and continue its own internal activity. It cannot re-enter the ordinary world.

- Living-world life has ended: no return, no respawn, no replacement body.
- Limbo continuity remains active: cognition and local interaction continue inside Limbo.
- A subject in Limbo is not treated as a living member of its former tribe for ordinary-world social presence.
- Other living subjects learn of the death only through their own observation, conversation, or later evidence. There is no global omniscient "whole tribe died" message.

## Floor and bounds

- One bedrock layer at Y=0.
- White concrete walking surface at Y=1.
- Subjects arrive at approximately X=0.5, Y=2, Z=0.5.
- The intended playable area is 128 x 128 blocks, centred on the origin.
- A visible pale perimeter wall is backed by a barrier layer.
- A server-side boundary guard clamps PAC residents inside the horizontal extent and safe vertical range.
- A terminal subject cannot travel from Limbo into any other dimension.

The bedrock layer is the physical safety floor. The barrier-backed perimeter and server guard are independent safety layers.

## Liminal layout

The initial generator is deliberately compact and deterministic:

- A large central hall with a higher ceiling.
- Four side rooms with different door positions.
- Cross corridors linking the central hall to the side rooms.
- An outer loop corridor connected to the rooms, allowing routes to be remembered and revisited.
- White and light-gray concrete walls, pale glass details, quartz ceilings and sparse sea-lantern lighting.
- Repeating floor patterns with subtle variations.

The layout is generated from absolute block coordinates when a new Limbo chunk is created. Existing chunks are not regenerated on reload, so later changes are not overwritten. The first implementation is a small hand-designed procedural layout, not an endless maze or massive noise-based terrain generator.

## Current implementation status

Implemented in code:
- Bedrock and white-concrete floor layers.
- Deterministic central hall, side rooms, corridors and loop layout on newly generated chunks.
- Barrier-backed perimeter.
- Safe arrival height.
- Server-side horizontal and vertical bounds enforcement.
- Travel guard that prevents terminal subjects leaving Limbo.
- Limbo residents remain movable and can participate in local speech.

Not yet verified in a live world:
- Chunk decoration timing and client lighting/visual presentation.
- Death transfer and subsequent save/reload continuity.
- Actual subject movement and navigation through the architecture.

The world generator is not considered runtime-verified until tested in a real Forge world.

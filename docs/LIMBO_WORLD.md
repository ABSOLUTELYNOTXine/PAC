# Limbo world and post-death continuity

## Intended experience

A subject's life in the ordinary Minecraft world ends irreversibly. It is not respawned into that world and no replacement entity inherits its identity or memories.

Limbo is a continuing place, not a frozen archive. The same subject keeps its UUID, autobiographical memory, private inventory and cognitive state after transfer. It can move, observe, speak with residents in the same dimension and continue its internal activity. It cannot travel back to the living world.

## Infinite terrain

Limbo is an unbounded X/Z world. There are no perimeter walls, barrier rings or artificial coordinate clamps.

The foundation is deliberately simple:
- Bedrock fills Y=0 through Y=69.
- White concrete forms the continuous walking surface at Y=70.
- A dense field of 42 braided, curved 3D strands fills the space above the walking corridor, roughly Y=80 through Y=132.
- The strands use white concrete, calcite, smooth quartz, quartz blocks, white and light-blue stained glass, with occasional sea-lantern accents.
- Each curve is calculated from absolute X/Z coordinates, so it continues across chunk boundaries without seams and extends indefinitely.
- Chunk generation evaluates each X/Z column and writes only the intersecting strand blocks, avoiding a full-volume 3D search for every block.

The entire Y=71..79 band remains free of strands, and the radius-eight central arrival pad remains clear through the full suspended field. The geometry is automated-test-covered; final visual density and navigation still require a live client check.

The generator runs when a Limbo chunk is first loaded/generated. Existing saved chunks are not blindly rewritten, so later terrain changes do not erase player edits. Legacy chunks with the former low floor are migrated to the Y=70 foundation.

## Arrival

- The concrete surface occupies Y=70.
- Entity feet are placed at Y=71, one block above the surface.
- Each subject receives a stable UUID-derived X/Z offset within five blocks of the origin.
- The central radius-eight arrival pad is kept clear of the floating strands.

The arrival position is stable across a reload and never places a subject inside a concrete block.

## Resident protection

Every PAC subject in Limbo is protected from ordinary damage and remains alive. The protection is applied by the server-side entity tick and the death-event guard. Administrative removal through the /kill command remains the deliberate exception.

A terminal subject cannot travel to any dimension other than Limbo. Limbo-local speech and movement remain enabled; terminal status blocks return to the living world, not cognition or agency.

## Runtime verification still required

The deterministic terrain and arrival-coordinate policies have automated tests. A live Forge session still needs to verify:
- death transfer before lethal damage, including save/reload after transfer;
- new chunks at distant positive and negative coordinates;
- arrival clearance and walking out of the central pad;
- continued movement and local speech among Limbo residents;
- ordinary damage immunity and /kill removal.

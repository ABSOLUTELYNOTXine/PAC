# PAC body, perception and action contract

## Initial population

- The first tribe contains exactly five subjects.
- Each subject has a persistent identity and a persistent skin assignment.
- Skin assignment is random at initial tribe creation, without duplicates within that tribe. It must not reroll on chunk unload, save/load, or restart.

## Player-equivalent body

PAC subjects use a custom server-side humanoid living entity with player-equivalent presentation and gameplay constraints. They are not literal ServerPlayer instances: ServerPlayer is bound to an actual network player connection and is not an appropriate base for autonomous world entities.

The custom body must reproduce the relevant player contract rather than merely wearing a player-shaped model:

- Player-like humanoid proportions, head orientation, arm/leg movement, and first-layer/outer-layer skin rendering.
- Nine-slot hotbar, 27-slot main inventory, four armour slots and offhand.
- Health, food, saturation, armour, damage, item durability, equipment and item-use rules.
- Vanilla crafting recipes and inventory transfer rules, but no instantaneous recipe execution.
- No direct item or block creation from recipe identifiers. Required ingredients and a known procedure must be present.
- The same world reach and interaction constraints as a player. No remote inventory manipulation of blocks or containers.

The entity remains an autonomous subject with its own cognition; the body is not a fake player account.

## Human-paced action

World actions have duration. The body must visibly perform the action and spend simulation time doing it.

Action latency is variable and state-dependent, not a single fixed delay:

- Familiar routine actions may be relatively quick.
- Unfamiliar, multi-step or uncertain procedures take longer.
- Crafting requires a sequence of real inventory/grid operations and a completion interval.
- A newly noticed event may interrupt or redirect an unfinished action.
- The subject must not receive an instantaneous result merely because a recipe or action is technically available.

Deep cognition and language inference must never run synchronously on Minecraft's server tick. They use asynchronous workers and return proposals/results to the server thread for validation.

## Visual perception: strict 80-degree field

The initial visual field is an 80-degree cone centred on the subject's current head/look direction (40 degrees either side of the look vector). This is the subject's simulated vision, not a change to the human player's own FOV setting.

A target is visually perceived only when all are true:

1. It is inside the configured vision range.
2. It is inside the 80-degree viewing cone.
3. A line-of-sight ray test from the eye position reaches it without an opaque obstruction.
4. The target is in the same dimension and currently available to the subject's senses.

A world interaction can begin only against a currently visible target. This applies to mining, attacking, harvesting, opening a block container, using a workstation, picking a visible item up, or selecting a visible entity as an interaction target.

The subject must turn its head/body to bring an off-axis target into view before interacting with it. No snap-targeting behind the subject.

## No omniscient server leakage

Minecraft's server necessarily has access to loaded world data for physics and collision. That information must not be passed directly into cognition.

The cognitive system receives only a sensory packet built from the subject's simulated senses. It must not:
- Enumerate all entities in a loaded chunk and expose them as known.
- Query unseen chests, inventories, recipes in the world, or hidden block contents.
- Use vanilla pathfinding as a source of omniscient map knowledge.
- Select a target outside its current visual field simply because the server knows its coordinates.

Collision is allowed to provide immediate physical feedback. Previously observed places may be remembered, but unobserved details remain unknown until seen or otherwise sensed. Hearing may produce a vague directional event, not exact visual information about the source.

## Cognition and action are separate

Perception creates evidence. Memory and the internal model interpret that evidence. Intentions arise from the subject's current cognitive state and may change. The body executes one validated action at a time with appropriate physical duration.

Do not implement the body as hundreds of independent Goal classes. A body-action interface is necessary; a hard-coded life-goal tree is not.

## Skin assets

- Use original, high-quality 64x64 Java player skin textures compatible with the classic player model.
- Prepare a collection of at least 20 visually distinct prehistoric/caveman skins, with coherent pixel-art style and readable faces/clothing.
- Avoid low-quality scraped/random skins. Prefer original commissioned or explicitly licensed assets.
- Choose five distinct skins for the initial tribe and persist each skin ID in the subject's saved data.
- The pack is an appearance resource only; it must not encode or prescribe personality.

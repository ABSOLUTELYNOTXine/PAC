# PAC body, perception and action contract

## Initial population

- The first tribe contains exactly five subjects.
- Each subject has a persistent identity and a persistent skin assignment.
- Skin assignment is random at initial tribe creation, without duplicates within that tribe. It must not reroll on chunk unload, save/load, or restart.

## Player-equivalent body

PAC subjects use a custom server-side humanoid living entity with player-equivalent presentation and gameplay constraints. They are not literal ServerPlayer instances: ServerPlayer is bound to an actual network player connection and is not an appropriate base for autonomous world entities.

The intended complete body contract includes:
- Player-like humanoid proportions, head orientation, arm/leg movement, and first-layer/outer-layer skin rendering.
- Nine-slot hotbar, 27-slot main inventory, four armour slots and offhand.
- Health, food, saturation, armour, damage, item durability, equipment and item-use rules.
- Vanilla crafting recipes and inventory transfer rules, with learned recipe execution restricted to the subject's stored ingredients and known procedures.
- No direct item or block creation from recipe identifiers. Required ingredients and a known procedure must be present.
- The same world reach and interaction constraints as a player. No remote inventory manipulation of blocks or containers.

The current body implementation includes:
- A persistent 36-slot main inventory split into nine hotbar slots and 27 main-storage slots.
- Four armour slots and an offhand slot mirrored to the entity's real equipment slots, for 41 private storage/equipment slots in total.
- A persisted selected hotbar slot and mainhand mirroring.
- No player-facing inventory or workbench screen. Right-click is a social-attention cue; shift-right-click shows a diagnostic text summary only.
- A held-item offer path: after close, addressed, face-to-face contact, an explicit offer can transfer the player's active-hand stack to the subject.
- Dropped-item collection after the subject perceives the item, approaches it physically and enters pickup range.
- A RecipeManager-backed 2x2 crafting service and per-subject learned-recipe memory. The former workbench UI is currently unregistered; a non-GUI demonstration/learning path is still required.
- A player-like movement-speed tuning value for the Mob controller. Exact world-space parity with Player still needs a measured live comparison.

The entity remains an autonomous subject with its own private storage and cognitive state; there is deliberately no GUI that exposes or directly edits its inventory. The current Java controller, however, still chooses most high-level movement and item actions. PACBrain has not yet taken over action selection.

## Central reticle and block placement

PAC has a player-equivalent centre reticle. It is not enough for a target to be somewhere in the 80-degree visual field.

- The reticle is the centreline of the subject's current head/camera direction.
- A server-side ray starts at the eye position and follows the look vector.
- For blocks, the first outline hit is the only direct block target for that action.
- For entities, a separate centre-ray entity test selects the first eligible entity that is not hidden behind a block.
- A block hit supplies the exact block, face and hit location.
- Placement is attempted in the adjacent cell across the hit face, using the selected BlockItem and the normal Minecraft placement context.
- The held stack, replaceability, collision, support, orientation, reach and item rules must all be validated before a block is placed.
- If the reticle hits air, a distant target, or an obstructed surface, there is no interaction target.
- The system must never use a memorised or server-provided coordinate to place a block that is not currently under the reticle.

Peripheral vision can notice a target, but the subject must turn and centre its aim before directly interacting with it. This applies to mining, container interaction, workstation use, and direct entity interaction.

The current PACPerspective utility implements 80-degree cone geometry, central block/entity targeting primitives, and the adjacent placement-cell calculation. The first registered PACSubjectEntity now uses the 80-degree cone and line-of-sight check to decide whether a player or peer enters its social memory. Central-reticle block/entity actions, Minecraft's 128-feature cognitive sensory adapter, and complete inventory/placement handling remain unwired.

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

A world interaction can begin only against a currently visible target. A target in peripheral vision is known to be present but cannot be directly interacted with until the subject turns and centres its aim.

## Spectator invisibility

A player in Spectator mode is absent from the subject's perceptual and social world:

- It cannot enter visual perception or central-reticle entity selection.
- Its coordinates, camera movement and presence are not exposed to cognition.
- Its chat is not delivered as a locally heard utterance.
- Local PAC speech is not delivered to spectator players.
- It cannot create remembered encounters or social relationships.

Survival and Creative players remain perceptible under ordinary visual, range and line-of-sight rules. Spectator exclusion must be enforced at every sensory ingress, not only in the entity-targeting helper.

## No omniscient server leakage

Minecraft's server necessarily has access to loaded world data for physics and collision. That information must not be passed directly into cognition.

The cognitive system receives only a sensory packet built from the subject's simulated senses. It must not enumerate all entities in a loaded chunk, query unseen chests or hidden block contents, use vanilla pathfinding as omniscient map knowledge, or select a target merely because the server knows its coordinates.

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

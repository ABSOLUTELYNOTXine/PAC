# PAC development roadmap

## 0.1 — Persistent individual substrate

- [x] Persistent identity and structured autobiographical memory scaffold
- [x] Individual relationship records and affect-state scaffold
- [x] Local speech transport and private communication-memory events
- [x] Spectator exclusion at visual-contact and player-chat ingress
- [x] Registered `pac:subject` entity with an independent `PACMind` saved in entity NBT
- [x] Keep autobiographical, social, workspace and world-event timestamps on one Minecraft game-tick clock, with legacy millisecond-save migration
- [x] Namespace visible-surface cache and new surface-relation identities by dimension ID plus block position; load legacy cache entries into the entity's current dimension
- [x] World-persistent registry for the initial five-subject tribe
- [x] Stable, distinct display names assigned by persistent tribe slot
- [ ] End-to-end persistence verification across chunk unload, restart and dimension transfer

## 0.2 — PAC Lab and RPCM

- [x] Versioned 128-feature observation / 12-feature motor schema
- [x] 80-degree voxel ray vision with occlusion
- [x] Central reticle, multi-step mining and face-based placement
- [x] Sensorimotor episode generator and human demonstration console
- [x] First trainable recurrent predictive model
- [x] Held-out evaluation and versioned checkpoint/optimizer resume
- [x] PAC Lab training workflow and checkpoint artifacts
- [x] Procedural multi-family maps and disjoint-family evaluation pipeline
- [x] Curriculum-controlled walking, strafing, sprinting, camera yaw/pitch and jump-action demonstrations
- [x] Player-sized collision body, acceleration/friction, air control, gravity, jump arc and step-height attempt in PAC Lab
- [x] Additional stairs, parkour-gap, low-ceiling and narrow-corridor geometry families with disjoint-family evaluation
- [x] Schema v1 OOD evaluation completed historically on divider/cross/rooms vs maze/open (MSE 0.024044 vs persistence 0.027477; old ray encoding, not comparable with v2)
- [x] Schema v2 fixes independent material/distance ray channels and rejects v1 datasets/checkpoints
- [x] Retrain and repeat held-out/OOD evaluation using schema v2 (OOD MSE 0.025681 vs persistence 0.029058, about 11.6% lower; simplified PAC Lab only)

## 0.3 — PACBrain predictive architecture

- [x] Add an individually persistent symbolic Reasoning Core alongside the predictive network
- [x] Track self-capability estimates from action outcomes and prediction errors
- [x] Store explicit world relations with evidence confidence and provenance
- [x] Maintain weighted beliefs with separate supporting/refuting evidence and conflict detection
- [x] Add bounded transitive deduction over explicit is_a, part_of and located_in premises
- [x] Generate competing hypotheses from contradictions and surprising outcomes
- [x] Generate internal epistemic goals from novelty, uncertainty, contradictions and repeated failures
- [x] Reflect on predicted-versus-observed outcomes and persist reasoning state per subject
- [ ] Expand grounded relation extraction beyond visible-surface material observations
- [ ] Evaluate deduction, calibration, hypothesis testing and goal completion on held-out tasks

- [x] Separate learned self/body and visible-world encoders
- [x] Central reticle and action-feedback encoders
- [x] Competitive four-channel global workspace
- [x] Bounded associative key/value memory
- [x] Separate recurrent self, world and integrated states
- [x] Predictive uncertainty and surprise heads
- [x] Modality-surprise allocation objective
- [x] Counterfactual candidate-action prediction interface
- [x] Per-subject recurrent/memory state export and restore
- [x] Training against PAC Lab and comparison with persistence baseline
- [x] First map-family generalisation evaluation
- [x] Export a versioned ONNX inference package with manifest and PyTorch/ONNX Runtime parity checks
- [x] Add versioned per-subject recurrent/associative state storage to entity NBT
- [x] Add optional asynchronous ONNX Runtime loading, strict tensor-contract validation and per-subject inference gating
- [x] Embed and validate ONNX metadata for PACBrain family, inference contract, sensory/action schema and recurrent dimensions
- [x] Add a manually invoked live probe that runs one real observation/action step and commits state only to the same subject UUID
- [x] Persist per-subject last salience and four-channel workspace diagnostics with recurrent state
- [x] Schedule one asynchronous recurrent inference step per living subject per server tick, with per-UUID backpressure and same-UUID NBT commits
- [x] Report active subjects, worker queue depth, inference duration and skipped ticks in runtime status
- [x] Implement the first server-side Minecraft 128-feature observation adapter from own-body state, 15 visual rays and central reticle
- [x] Encode real MoveControl forward/strafe targets and sprint into motor channels 0, 1 and 11
- [x] Encode measured head yaw and pitch deltas into motor channels 2 and 3
- [x] Record a vanilla jump reflex for visible low obstacles and seal it into the executed motor trace
- [x] Replace the selected-slot observation placeholder with each subject's real selected hotbar index
- [x] Record selected hotbar state for the first three schema-v2 choices
- [ ] Implement human-paced mining, block placement and item-use motor channels
- [ ] Expand model-controlled hotbar selection to all nine slots through a revised action schema
- [ ] Replace the fixed hunger placeholder with real body state or a revised training schema
- [ ] Integrate persistent per-subject PACBrain state into live decisions
- [ ] Build goal-conditioned action selection from predicted outcomes

## 0.35 — First embodied exploration and dialogue

- [x] One subject-owned intention arbiter and one direct motor controller
- [x] Candidate movement targets sampled from clear visual rays inside the 80-degree field of view
- [x] Local downward visual ray to find walkable surfaces in open areas and caves without remote heightmap lookup
- [x] Remember recently observed surface types and positions in bounded per-subject state
- [x] Visible destination and line-of-sight validation before motor commands
- [x] Direct movement through MoveControl with collision/progress feedback; no pathfinding or remote route lookup
- [x] Separate action outcomes from randomized no-action control outcomes
- [x] Persist action/control estimates independently for every subject
- [x] Limited English/Russian input-phrase recognition for greetings, identity, action, destination, inventory, and social prompts; all PAC-authored responses are English
- [x] Report current action and coarse destination from the live motor intention
- [x] Classify obvious offers and threat-like statements into distinct communication acts with different urgency
- [x] Give warning and offer intents priority over greeting tokens in mixed messages
- [ ] Ground threat assessment in perceived context and learn an appropriate protective response
- [x] Arbitrate one nearby subject to answer instead of broadcasting duplicate replies
- [x] UUID-addressed PAC-to-PAC greetings and one-response peer exchanges with pairwise cooldowns
- [x] Perceive nearby PAC subjects as individuals and update each subject's own relationship model
- [x] Update the sender's own social record after a directed peer utterance
- [x] Retrieve earlier messages from the same speaker's personal autobiographical history
- [x] Answer basic environment questions from recent personally perceived surface memories, never from hidden world state
- [x] Derive curiosity and social-approach drives from individual uncertainty, affect, novelty and workspace attention
- [x] Allow socially motivated approach only toward a currently perceived player
- [x] Give explicitly addressed player messages priority over unrelated movement and approach before responding
- [x] Hear player chat within the 48-block acquisition range while requiring close face-to-face contact before answering
- [x] Keep locomotion, social approach and idle attention under one revisable intent controller
- [x] Prevent peer-initiative gaze changes while a direct player conversation is pending or generating
- [x] Preserve player messages for bounded retry after local language inference failures
- [x] Deduplicate retried incoming utterances by message UUID and store generated utterances only when speech is emitted; keep schema-v1 NBT histories loadable
- [x] Add embedded SmolLM2 INT4 language-model load, status and inference diagnostic commands
- [x] Smoke-test the exported INT4 model with the pinned ONNX Runtime GenAI CPU runtime before artifact publication
- [x] Add a Windows-only Java/JNI smoke test that loads embedded INT4 resources and generates a structured PAC turn
- [ ] Evaluate PAC fine-tuned SmolLM2 dialogue quality, intent accuracy and latency in a live Forge session
- [x] Add a structured local-language turn contract for bounded follow-speaker, stop and visible-item-collection proposals, validated by the server-side motor
- [x] Include the nearest line-of-sight visible and storable dropped item in dialogue context before the model can propose collection
- [x] Add action-stratified held-out evaluation with exact action accuracy and per-class precision, recall and F1
- [x] Expand the dialogue corpus to 529 authored situations (335 NONE, 66 FOLLOW_SPEAKER, 64 STOP and 64 COLLECT_VISIBLE_ITEM)
- [x] Add 96 incoming multi-turn contexts, balanced at 24 per action, and evaluate them in a separate held-out group
- [x] Expand proactive dialogue to 48 grounded openers and 36 deliberate-silence examples
- [x] Canonicalize generated action JSON before free-form reply text and strengthen action-token training loss to 8x
- [x] Preserve the newest complete private dialogue turns in the language prompt within a 520-character budget
- [ ] Broaden grounded everyday dialogue and personally observed experience references beyond the current authored corpus
- [x] Verify embedded language-model files with SHA-256 and detect stale bundle manifests when updating
- [ ] Broaden from bounded command intents to grounded, compositional and multi-step natural-language instructions
- [x] Keep PAC-owned byte-GRU language research model, corpus, trainer and ONNX export as a separate experiment; it is not the live dialogue backend
- [x] Set live SmolLM2 dialogue to English and keep UI, entity names and item labels English
- [ ] Evaluate fine-tuned SmolLM2 dialogue quality, action accuracy and latency in a live Forge session
- [ ] Improve semantic grounding and context-sensitive multi-turn dialogue using each subject's own perceived experiences
- [ ] Replace hand-authored intention scoring with PACBrain-informed candidate-action evaluation
- [ ] Broaden action experiments beyond movement progress, add repeated trials and held-out causal evaluation
- [ ] Validate movement, group cohesion, language replies and language-to-action behavior in a live Minecraft session

## 0.34 — Limbo research dimension

- [x] Infinite X/Z terrain generation without a barrier boundary
- [x] Bedrock foundation from Y=0 through Y=69 and white-concrete floor at Y=70
- [x] Thin, wavy white-concrete strands generated from absolute world coordinates
- [x] Stable clear arrival pad above the Y=70 concrete floor (entity feet at Y=71)
- [x] Migrate legacy chunks from the old low-altitude floor
- [x] Protect every PAC subject in Limbo from ordinary damage; command-based removal remains available
- [x] Keep thin white-concrete strands above the walking corridor
- [x] Intercept lethal damage before health reaches zero and attempt transfer to Limbo
- [x] Add regression tests for first lethal hit, non-lethal hit, already-terminal and Limbo cases
- [ ] Verify a real lethal-hit transfer, Limbo protection, save/reload and command removal in a live client
- [ ] Verify new-chunk generation and old-chunk migration in a live client

## 0.4 — Player-equivalent subject body

- [x] Temporary vanilla wide-player model renderer with player-height scaling
- [x] Tune the Mob movement attribute for player-equivalent walking pace through one shared motor coefficient
- [ ] Measure player and subject world-space speed side-by-side in a live Minecraft session
- [x] Use Minecraft's native sprint speed modifier as a separate, context-sensitive pace
- [x] Trigger sprint only for urgent item pickup, high-curiosity long moves or catching up with an approaching/moving-away social contact
- [x] Drive limb cadence from actual travel distance so walking and sprinting animate at different real rates
- [ ] Individual persistent skins and appearance variation
- [x] Persistent 36-slot main inventory and item-stack merging
- [x] Nine-slot hotbar with per-subject selected-slot persistence and mainhand mirroring
- [x] Four armour slots and offhand slot mirrored to vanilla LivingEntity equipment
- [x] Persist 41 private storage/equipment slots: nine hotbar, 27 main, four armour and offhand
- [x] Keep the subject's inventory internal and remove the player-facing inventory/workbench GUI
- [ ] PACBrain action-schema v3 for selecting all nine hotbar slots and using offhand directly
- [x] Learn supported 2x2 recipes from successful player crafting events that each subject can directly perceive; store each observation in private memory
- [x] Consume ingredients from subject inventory and preserve recipe remainders on craft
- [x] Keep the legacy crafting-menu cleanup path transaction-safe; normal subject interaction does not open a player-facing inventory screen
- [x] Record visible player crafting demonstrations as subject-private recipe memories
- [x] Execute only a recipe personally demonstrated to that subject, using a server-validated 2x2 ingredient assignment
- [x] Plan ingredients, result and remainders before committing an inventory change
- [x] Preserve learned-recipe knowledge through entity NBT save/reload and isolate it per subject
- [ ] Let subjects independently select which learned recipe to execute without a player command
- [ ] Verify visible recipe demonstration, private memory persistence and `/pac craft` execution in a live Minecraft session
- [x] Expose carried item summaries in subject inspection and inventory dialogue
- [x] Collect only currently perceived item entities after physically approaching them
- [ ] Verify real dropped-item collection, menu transfers and inventory persistence in a live session
- [x] Persistent armour and offhand storage mirrored into vanilla LivingEntity equipment slots
- [ ] Autonomous selection, equipping and use of armour/offhand items
- [ ] Provide subject-mediated item return and transfer without exposing the private inventory menu
- [x] Accept a player's held item stack from a close, addressed "take this" offer
- [ ] Human-paced mining, block placement and item use through the central reticle
- [x] Integrate the 128-feature Minecraft observation adapter with fifteen visible rays and central-reticle perception
- [ ] Implement live central-reticle mining, block placement and item-use actions with server-side reach, collision and inventory validation
- [ ] No unseen-world leakage to cognitive state or target selection
- [x] No player-facing storage menu; inspect internal storage only through diagnostic text
- [x] Add a stable Ash-led local formation so the initial five do not freely disperse in independent directions
- [ ] Validate group cohesion, leader reacquisition, movement speed and contact approach in a live Forge session
- [ ] Full locomotion, collision, interaction and survival behaviour in live Forge; PAC Lab physics is a training simulator, not proof of Minecraft parity

## 0.5 — Social cognition and language

- [x] Individual social-contact records and relationship estimates
- [x] Speaker-specific autobiographical recall for earlier chat messages
- [x] Perceive nearby PAC subjects as individuals, not just players
- [x] Enable directed subject-to-subject greetings and one-response exchanges
- [x] Add an initial balanced 96-example multi-turn dialogue corpus and a separate held-out contextual-quality report
- [ ] Demonstrate compositional, memory-grounded multi-turn conversations in live Forge sessions
- [ ] Represent other subjects and players through persistent, changing models
- [ ] Learn social expectations from witnessed interactions and their outcomes
- [x] PAC-owned UTF-8 byte tokenizer and recurrent text decoder as an experimental research branch, not the live dialogue backend
- [ ] Evaluate and improve grounding of words and references in personally perceived experiences
- [ ] Demonstration-based and communication-based knowledge transfer
- [ ] No shared private memory or hive-mind synchronisation

## 0.6 — Cultural accumulation and research

- [ ] Discover affordances and procedures through grounded experimentation
- [ ] Learn tool and material regularities from observation and interventions
- [ ] Share practices through demonstration and speech
- [ ] Evaluate transfer, uncertainty, memory consolidation and individual differences
- [ ] Separate computational milestones from claims about subjective experience

## Reasoning Core boundary

The Reasoning Core is a bounded evidence-driven symbolic subsystem. It does not yet provide broad semantic understanding, unrestricted multi-step planning, complete causal discovery or demonstrated subjective experience. Language generation receives its evidence summary and active epistemic questions, but remains a separate communication interface.

## Research gate

A successful build, fluent speech or survival performance does not prove subjective experience. Every milestone requires reproducible tests, held-out evaluation and explicit evidence limits. The current Java cognitive scaffold, the Python PACBrain and live Minecraft behaviour must be integrated and evaluated rather than treated as one already-complete system.

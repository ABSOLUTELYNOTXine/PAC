# PAC — Proto-Artificial Consciousness

**Status:** research prototype exploring persistent, socially situated artificial subjects. The project does not claim to have demonstrated machine consciousness.

## Target
- Minecraft Forge 1.20.1, Java 17
- Five persistent subjects with player-like bodies and individually saved cognition
- Strict 80-degree vision, central-reticle interaction and spectator invisibility
- Individual autobiographical memory, affect, relationships and social learning
- Local communication and an unbounded post-death Limbo dimension
- PAC-native trainable recurrent cognitive architecture

## Cognitive architecture

The repository contains the original RPCM predictive model and the newer integrated PACBrain architecture. PACBrain separates self/body, visible-world, reticle and action-feedback streams; uses a competitive global workspace and bounded associative memory; maintains separate recurrent self, world and integrated states; predicts future observations and uncertainty; and can compare counterfactual action outcomes.

The Python training pipeline produces a versioned PACBrain checkpoint and a stateful ONNX inference step. The Forge mod now includes the ONNX Runtime CPU dependency, a bounded asynchronous inference service, explicit load/status/unload commands, and independent NBT storage for each subject's recurrent and associative state.

This infrastructure does not yet mean PACBrain controls the living subjects. A server-side Minecraft observation adapter emits a 128-feature schema-v2 packet from the subject's own body, 41-slot inventory/equipment state, fifteen visual rays and central reticle. Automatic asynchronous inference captures one observation/action pair per living subject and commits recurrent state only to that subject's UUID. The Java controller records forward/strafe, actual head yaw/pitch, sprint, selected hotbar state for the first three slots and a vanilla jump reflex for a visible low obstacle. Live mining, block placement and item-use channels remain unimplemented; hunger is still a fixed training-default feature. PACBrain outputs still do not select or execute actions; the Java cognitive scaffold remains in control.

## Compact embedded conversational model

PAC's in-game dialogue uses SmolLM2-135M-Instruct as a compact pretrained base model, then applies a PAC LoRA fine-tune using the original tribe-dialogue corpus in `native-model/datasets/language/seed_dialogues.jsonl`. The final model is exported as an INT4 CPU ONNX Runtime GenAI model. The base model is Apache-2.0; its provenance and license are included in the embedded model bundle. PAC does not claim the base weights as its own.

The fine-tune targets informal English conversation between tribe members: short natural turns, opinions, uncertainty, teasing, disagreement, camp life, shared work and resource planning. The corpus now contains 529 authored situations: 337 NONE, 64 FOLLOW_SPEAKER, 64 STOP and 64 COLLECT_VISIBLE_ITEM. It includes 96 grounded incoming multi-turn contexts, balanced at 24 per action, and held-out evaluation reports contextual incoming quality separately from single-turn replies and proactive initiative. Every target puts the bounded action decision first, before free-form speech; training applies an 8x token-loss weight to action-label tokens so the longer reply cannot drown out the decision. Evaluation uses the same temperature, top-p, top-k and repetition-penalty settings as the embedded Forge runtime. The expanded initiative set has 48 grounded speech examples and 36 deliberate silence cases. Training balances the four action classes and keeps ordinary incoming replies, multi-turn replies and initiative behaviour from collapsing into one group. The held-out contextual gate requires at least 12 examples, 60% valid structured outputs, 60% non-empty replies and 50% unique replies; this is still a minimum quality gate, not strong statistical evidence. The server revalidates any proposed visible-item collection target before acting. This remains a compact conversational prototype, not a demonstrated general-purpose reasoning model.

The combined PAC Native Models and Forge Build workflow fine-tunes SmolLM2, converts it to INT4 CPU GenAI format, builds the matching ONNX Runtime GenAI Java/JNI runtime and embeds the complete model directory inside the Forge JAR. On the first `/pac language load`, PAC extracts the directory to `config/pac`. No external server, hosted API, manual model copy or Python installation is required in-game.

Each NPC supplies its own autobiographical memories, beliefs, relationships, activity, tribal-plan evidence and recent conversation. The last dialogue turns are stored separately in that subject's NBT; prompt construction keeps the newest complete prior turns within a 520-character budget, in chronological order, and excludes the current incoming message from the prior-history field. Ash does not receive Flint's private conversation history.

## First in-game demo

Use /pac spawn in a Forge 1.20.1 world to create the initial group of five persistent subjects. Each subject keeps its own PACMind, a player-shaped 41-slot inventory (9 hotbar, 27 main inventory, four armour slots and an offhand slot), relationship state and versioned PACBrain recurrent-state container in entity NBT. It records players and other subjects only inside its 80-degree line-of-sight perception cone, ignores Spectator players, and receives eligible local chat through distance-and-occlusion based speech transport.

The current embodied controller can explore visible walkable surfaces, approach a currently perceived player when its individual social drive is high, and approach visible dropped items for collection. Right-clicking a subject requests social attention; Shift-right-click displays a diagnostic summary of memories, relationships, learned action contexts and carried items. The subject keeps a private 41-slot inventory/equipment store, but normal interaction does not expose it through a player-facing workbench. Recipes can now be learned without opening that inventory: when a player successfully crafts an item on a real crafting grid, each living PAC subject within eight blocks that can actually see the player records the matching recipe in its own private memory. Only recipes supported by the subject's 2x2 crafting capability are learned. This is observation-based learning, not shared recipe-book access. `/pac craft <subject> <recipe-id>` is still an explicit server-side execution test that uses that subject's private inventory and refuses to act unless the recipe was personally observed and remembered. The NPC does not yet independently choose when or what to craft.

PAC-generated names, UI labels, item labels and dialogue remain English. The PAC-native model receives each subject's own memories, beliefs, relationship estimate, current activity, tribal plan and carried inventory.

This is not yet full player parity. Armour and offhand now use vanilla LivingEntity equipment slots, and the nine-slot hotbar is persistent, but PACBrain schema v2 records only the first three hotbar choices. A close, addressed "take this" offer can transfer the player's held stack into the subject's inventory; a full inventory leaves the stack untouched. Human-paced mining, block placement and item use, autonomous selection of which individually observed recipe to craft, and model-controlled selection of all nine hotbar slots remain future work. `/pac craft` is an explicit player-triggered test command; successful observed player crafting is the current non-GUI recipe-learning route. The inventory menu is direct storage access, not a simulated physical exchange.

## Optional PACBrain ONNX runtime

The trained ONNX model is kept outside the mod JAR. Put the exported `pac_brain_step.onnx` file at:

```text
config/pac/pac_brain_step.onnx
```

Then use:
- `/pac brain status` to inspect whether the model is loaded;
- `/pac brain load` to load it asynchronously on the CPU worker;
- `/pac brain test` to run one synthetic inference step without changing any subject;
- `/pac brain probe <subject>` to process one real sensory/action packet and commit only that subject's recurrent state;
- `/pac brain unload` to release the native session.

The Forge JAR includes the ONNX Runtime CPU dependency and native runtime libraries. No separate Java or Python installation is required for the in-game loader. The ONNX model itself must be copied from the `pac-brain-checkpoint` GitHub Actions artifact produced by the `PAC Native Models Training` workflow.

Loading the model starts continuous asynchronous inference for each living PAC subject. Each server tick submits one real 128/12 observation/action pair and the subject's own private NBT state. A per-UUID gate prevents overlapping steps; if a previous request is still running, that tick is skipped instead of building a backlog. Results return to the server thread and update only the same live subject's recurrent state, salience and workspace diagnostics. Shift-right-click inspection shows the saved diagnostics. The Java controller still owns movement and interactions; no PACBrain output is applied as an action. `/pac brain status` also reports the last inference duration, number of in-flight subjects, queued worker tasks and server ticks skipped due to per-subject backpressure. `/pac brain probe <subject>` remains available for an additional manual step when that subject has no request in flight. The remaining motor channels and validated model-driven action selection are still future work.

## Limbo

Limbo uses bedrock from Y=0 through Y=69, a white-concrete floor at Y=70, and thin wavy white-concrete strands floating above the walking corridor. Its terrain is generated from absolute coordinates and has no barrier perimeter. Subjects arrive with their feet at Y=71 on a clear central pad and are protected from ordinary damage; /kill remains the explicit administrative removal command.

The transfer policy and Limbo geometry have automated tests. A live session is still required to verify lethal-hit transfer, long-distance chunk generation, movement out of the arrival pad and save/reload continuity.

## PAC Lab

The headless voxel sandbox supplies perspective-limited experience: player-like movement and collision, 80-degree ray vision, central-reticle mining and placement, and versioned observation/action trajectories. GitHub Actions trains and evaluates checkpoints, exports ONNX inference, checks it against PyTorch/ONNX Runtime and stores artifacts.

The sandbox is not a full Minecraft emulator. The 128-feature Minecraft observation adapter and asynchronous PACBrain inference runtime are integrated into Forge, but live action coverage is partial: movement, look, sprint, selected hotbar state for the first three choices and a Java-controlled jump reflex are recorded; mining, placement and item use are not. PAC Lab's mining and placement mechanics are simulator capabilities, not proof of live Minecraft parity.

## Research boundary

PACBrain is the trainable sensorimotor predictive architecture; it is not itself the language model. PAC also has a separate early PAC-native byte-level language generator trained from scratch. Neither subsystem is a complete agent or proof of subjective consciousness. PACBrain currently learns from simplified voxel trajectories, and its counterfactual interface predicts action outcomes without yet providing autonomous high-level decision-making.

See [docs/PAC_BRAIN_ARCHITECTURE.md](docs/PAC_BRAIN_ARCHITECTURE.md), [docs/PAC_NATIVE_MODEL.md](docs/PAC_NATIVE_MODEL.md), [docs/ROADMAP.md](docs/ROADMAP.md), and [native-model/README.md](native-model/README.md).

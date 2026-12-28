# PAC Native Model — PACBrain research and deployment boundary

## Current truth

PAC contains three distinct, connected-in-progress computational subsystems:

1. The live Forge mod contains the Java cognitive scaffold: autobiographical events, individual affect, relationships, a bounded symbolic Reasoning Core, the current movement controller and social interaction rules.
2. `native-model/` contains PACBrain, a trainable recurrent predictive model implemented in Python/PyTorch and trained in the headless PAC Lab.
3. `native-model/` also contains PACLanguageModel, a separate byte-level recurrent language generator initialized and trained from scratch on original PAC dialogue examples.

These are not yet one unified neural architecture. PACBrain currently updates perceptual prediction state while the Java reasoning and behaviour systems still control most decisions. PACLanguageModel generates text from each subject's supplied private context; its seed corpus and conversational capability are still limited.

The predictive model is now connected to the live Forge sensory loop: the server captures a subject's own 128-feature observation and the motor command that produced its current body state, runs ONNX inference asynchronously, and commits recurrent/associative state back to the same subject UUID. The Java intention controller still owns movement and interaction; PACBrain outputs do not yet select or execute actions. The subject inventory now has the standard 36 main/hotbar positions plus four armour and one offhand position; these equipment slots mirror to vanilla LivingEntity equipment so normal armour attributes and hand queries can use them. The selected hotbar slot is persisted independently for each subject. The schema-v2 motor contract exposes only three one-hot selection channels, so the model does not yet control all nine hotbar slots.

## PAC-native conversational language model

The previous Qwen/llama.cpp integration has been removed. PAC does not use a third-party pretrained language model, external inference server, hosted language API or downloaded weights.

The language faculty is a separate architecture authored in `native-model/src/pac_rpcm/language.py`:
- a PAC-owned reversible UTF-8 byte tokenizer with 256 byte values and three special tokens;
- a two-layer recurrent GRU language generator, default hidden size 128;
- random initialization and training from scratch;
- an original PAC tribe dialogue seed corpus under `native-model/datasets/language/`;
- its own held-out-example training and validation path;
- a stateful ONNX step export, checked against PyTorch and ONNX Runtime over successive recurrent steps.

The Java `PACNativeLanguageModel` loads the PAC graph from `config/pac/pac_language_step.onnx` and performs token-by-token generation in-process. The Forge JAR contains the trained ONNX graph under `assets/pac/models/`; if the config copy is absent, the first `/pac language load` extracts it automatically. A user-provided file in `config/pac` remains an override. It does not contact localhost or start another program. The byte vocabulary can represent Unicode input, but generated in-game dialogue is intentionally English-only.

The committed corpus now contains 155 original short situations covering scouting, camp planning, supplies, peer conversation, uncertainty, warnings and apologies. It is a seed corpus, not a large natural-language dataset. A successful training run and numerical ONNX parity do not establish fluent or reliable conversation. The model still needs substantially more varied original dialogue, held-out language evaluation, real in-game latency measurements and grounded multi-turn tests. Do not describe the seed model as a finished open-domain conversational system.

The shared language weights are an initial common capability. Each subject's own memories, beliefs, questions, inventory summary and relationship estimate are supplied from that subject's private state at generation time. No private memory is copied between subjects by the language runtime. Individual language adaptation and persistent conversational hidden state remain future work.

Training and export:

```bash
cd native-model
PYTHONPATH=src python -m pac_rpcm.language_training \
  --dataset datasets/language/seed_dialogues.jsonl \
  --output artifacts/pac_language_checkpoint.pt \
  --epochs 8 --batch-size 8 --sequence-length 1536
PYTHONPATH=src python -m pac_rpcm.export_language_onnx \
  --checkpoint artifacts/pac_language_checkpoint.pt \
  --output artifacts/pac_language_step.onnx \
  --manifest artifacts/pac_language_step.json
```

The combined GitHub Actions workflow tests, trains and exports this model alongside PACBrain, then embeds the language ONNX file inside the Forge JAR. Users only need the Forge artifact; `/pac language load` extracts the model automatically on first use.

PyTorch is used as the tensor/training framework and ONNX Runtime as the local graph executor. Neither supplies PAC with pretrained language weights or a third-party model architecture.

## PACBrain v0.2

The current PAC Lab schema is version 2:
- 128 observation features;
- 12 motor-action features;
- separate self/body, visible-world, central-reticle and immediate-feedback streams;
- five mutually exclusive material/no-hit channels per visual ray, plus an independent distance value.

PACBrain uses separate learned encoders for the four sensory streams and action input. The streams compete for a limited global workspace. Separate recurrent processes maintain self/body, visible-world and integrated state. A bounded 32-slot associative memory retrieves and stores latent episodes. Prediction, uncertainty, surprise/salience and modality-allocation heads are trained against subsequent observations.

The model can compare counterfactual candidate actions without committing those imagined states to the subject's actual memory. It still does not independently choose high-level goals or generate natural-language text.

## Training and evidence

The training pipeline:
1. creates or loads perspective-limited observation/action trajectories;
2. holds out complete episodes where possible;
3. trains the predictive architecture;
4. evaluates against a persistence baseline;
5. optionally evaluates on disjoint geometry families;
6. saves a versioned checkpoint with model weights, optimizer state, schema, configuration and metrics.

The documented schema-v2 geometry-transfer run reported an OOD MSE of 0.025681 versus a persistence baseline of 0.029058 on held-out maze/open layouts. This result measures transfer inside the simplified PAC Lab simulator. It does not demonstrate transfer to Minecraft, general reasoning, language competence or consciousness.

The current training data is generated by PAC Lab, not collected from live Minecraft. The Forge observation adapter emits the 128-feature schema-v2 packet using the subject's own body, carried main-inventory material counts, selected hotbar index, fifteen visual rays and central reticle. The 12-channel adapter records issued forward/strafe targets, measured head-yaw/pitch changes, the executed vanilla jump reflex, the selected hotbar slot when it is one of the first three indices, and sprint. Mining, placement and item use are not implemented as live motor channels; hunger remains a documented placeholder. The jump reflex is Java-controlled, not selected by PACBrain. The new PAC Lab body simulation is richer than the live controller, so transfer must be measured rather than assumed. See [PAC_MINECRAFT_SENSOR_ADAPTER.md](PAC_MINECRAFT_SENSOR_ADAPTER.md).

## Versioned ONNX inference export

The training pipeline exports a JVM-consumable ONNX step model after training:

```bash
PYTHONPATH=src python -m pac_rpcm.export_onnx \
  --checkpoint artifacts/pac_brain_checkpoint.pt \
  --output artifacts/pac_brain_step.onnx \
  --manifest artifacts/pac_brain_step.json
```

The exporter embeds model-family, inference-contract, observation/action dimensions, hidden size and memory capacity as ONNX custom metadata. The Forge loader checks those values before checking tensor names, types and exact shapes. It also compares ONNX Runtime with PyTorch over sequential inference steps, including recurrent state and associative-memory updates. The JSON manifest records schema version, tensor names, data types and shapes.

The Forge entity has a versioned `PACBrainStateData` NBT container for each subject. It persists the three recurrent vectors, memory key/value arrays, valid mask and write cursor. NBT stores the float tensors losslessly as raw IEEE-754 bits in integer arrays; malformed, non-finite or mismatched state is discarded as a whole.

## Optional Forge ONNX runtime

The Forge mod bundles the ONNX Runtime CPU Java dependency and native libraries. It does not embed the model file, so the model remains independently replaceable and the JAR does not contain training artefacts.

Copy the exported file `pac_brain_step.onnx` to `config/pac/pac_brain_step.onnx`, then run:
- `/pac brain status`
- `/pac brain load`
- `/pac brain test`
- `/pac brain probe <subject>`
- `/pac brain unload`

The Forge state container and loader currently support the exported default dimensions only: hidden size 128 and 32 associative-memory slots. The standard training workflow is fixed to this configuration.

Loading is asynchronous, runs on one bounded CPU worker and validates every expected schema-v2 input/output node, tensor type and exact shape. The scalar uncertainty and salience outputs are checked as [1,1] tensors; the model's 128-feature prediction is checked separately. An individual subject may have at most one in-flight step; its gate remains held until the returned state is committed to the same live subject UUID on the server thread or the stale result is explicitly discarded. The entity-tick coordinator submits one step per server tick while the model is loaded. If the previous inference is still running, that subject's current tick is skipped instead of queuing a stale action/observation pair. Load and unload operations pause new scheduling. The native tensor inference runs on the worker, not on the Minecraft server thread. `/pac brain status` reports completed steps, the last step duration, in-flight subjects, queued worker tasks and skipped server ticks so CPU backpressure can be observed instead of hidden.

The `/pac brain test` command executes one zero-valued diagnostic step against a temporary UUID and discards the result. This proves that the loaded native session can execute and return valid tensors, but it does not modify a subject or test real perception. The automatic entity-tick coordinator captures a real observation/action pair for each living subject and commits successful steps only to that subject's live UUID. The step's salience, four workspace weights and occupied memory-slot count are persisted with that subject and shown on Shift-right-click inspection. `/pac brain probe <subject>` remains a manual extra step when no automatic request is in flight. This continuous loop updates internal state only; no model output selects or applies movement.

A successful model load proves only that the native runtime can open the supplied ONNX file. It does not prove sensory grounding, language understanding, agency or consciousness.

## JVM integration boundary

The remaining integration stage needs to:

1. finish the missing live motor channels for jump, mining, placement, use and hotbar selection, and remove fixed hunger/selected-slot placeholders;
2. add a goal-conditioned action-selection layer that evaluates PACBrain predictions without bypassing current perception, collision, reach or inventory checks;
3. collect real Minecraft observation/action trajectories and evaluate them against held-out worlds and tasks;
4. compare simulated camera/body trajectories with vanilla-player movement before transferring controller parameters;
5. allow model outputs to influence actions only after reproducible live tests show improved task performance and safe action validation.

Do not feed whole-world entity lists, hidden inventory contents, undiscovered recipes, spectator data or remote chunk maps into the sensory adapter. The model's training schema is a contract, not permission to expose server-side world state.

## Player-mediated recipe learning

The subject workbench exposes a real 2x2 crafting grid, the subject's stored inventory/equipment and the player's inventory. Recipe matching and assembly use the active server RecipeManager. The subject's main inventory provides ingredients; each successful craft records that exact recipe ID as a private discovery memory for that subject. Container remainders are returned to storage or the player, and unconsumed grid stacks are returned when the menu closes.

This does not preload the recipe catalogue into PACBrain or give every subject shared recipe knowledge. The subject learns a recipe only after a successful crafting demonstration through its own workbench. The workbench is player-mediated, and /pac craft <subject> <recipe-id> exposes a server-side execution test for recipes that subject has learned. The execution service uses only that subject's inventory, matches actual ingredients against the current RecipeManager, computes output and remaining container items before changing anything, and performs no mutation if the inventory cannot contain the full result. The learned recipe remains in that subject's bounded autobiographical memory and survives save/reload. Autonomous selection of what to craft is still a separate behavior task; the command is not evidence that the NPC has chosen the goal itself.

## Individuality and knowledge isolation

A shared base architecture is not a shared mind. Each subject must have its own recurrent state, autobiographical memory, social beliefs, affective history and personal adaptation.

The shared model weights may define common initial sensorimotor capabilities, but each subject receives independent recurrent state and associative memory. Subject-specific learning must not silently change another subject's knowledge. Any knowledge another subject learns must reach the others through observed demonstrations, communication or other explicitly perceived evidence.

The common initial model may learn generic sensorimotor regularities in controlled training environments, but it must not be preloaded with Minecraft technology knowledge such as hidden recipes, ore locations or a technology tree.

## Language boundary

Live in-game dialogue uses the separate PACLanguageModel through PACLanguageRuntime. Its own byte tokenizer and recurrent decoder are trained from random initialization using the original corpus in native-model/datasets/language/. The current original starter set has 155 dialogue examples and is English-only. This is the beginning of a PAC language faculty, not yet a capable open-domain conversational model. Generated in-game dialogue remains English-only.

The Java prompt includes only the individual subject's recent memories, evidence-based beliefs, active questions, relationship estimates, current activity, carried items and current utterance. Each subject also persists its own recurrent language hidden state in entity NBT; model weights are a shared starting capability, while private memories, recurrent context and relationship state remain individual. The language model currently has no large-scale original corpus, dialogue-quality benchmark or demonstrated multi-turn semantic competence. Individual language adaptation and stronger grounding remain research tasks.

PACBrain remains the distinct predictive/sensorimotor model. It has no text-generation head and is not currently the source of language-model weights.

## Consciousness boundary

No architecture, training loss, benchmark score, dialogue sample or behavioural imitation proves subjective experience. PAC can test integration, continuity, learning, self/world modelling, prediction, uncertainty, memory and flexible behaviour. Whether those properties entail phenomenal experience remains unresolved. Report mechanisms and evidence honestly; do not automatically declare the system conscious or automatically deny the possibility.

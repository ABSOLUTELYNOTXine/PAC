# PAC Native Model — PACBrain research and deployment boundary

## Current truth

PAC contains three distinct, connected-in-progress computational subsystems:

1. The live Forge mod contains the Java cognitive scaffold: autobiographical events, individual affect, relationships, a bounded symbolic Reasoning Core, the current movement controller and social interaction rules.
2. `native-model/` contains PACBrain, a trainable recurrent predictive model implemented in Python/PyTorch and trained in the headless PAC Lab.
3. `native-model/` also contains PACLanguageModel, a separate byte-level recurrent language generator initialized and trained from scratch on original PAC dialogue examples.

These are not yet one unified neural architecture. PACBrain currently updates perceptual prediction state while the Java reasoning and behaviour systems still control most decisions. The live SmolLM2-based dialogue runtime generates text from each subject's private context. The separate PAC byte-GRU remains an experimental architecture.

The predictive model is now connected to the live Forge sensory loop: the server captures a subject's own 128-feature observation and the motor command that produced its current body state, runs ONNX inference asynchronously, and commits recurrent/associative state back to the same subject UUID. The Java intention controller still owns movement and interaction; PACBrain outputs do not yet select or execute actions. The subject inventory now has the standard 36 main/hotbar positions plus four armour and one offhand position; these equipment slots mirror to vanilla LivingEntity equipment so normal armour attributes and hand queries can use them. The selected hotbar slot is persisted independently for each subject. The schema-v2 motor contract exposes only three one-hot selection channels, so the model does not yet control all nine hotbar slots.

## Compact embedded conversational model

The live dialogue runtime uses SmolLM2-135M-Instruct as a compact pretrained base. PAC fine-tunes it with LoRA on original tribe dialogue examples and merges those updates into the local model weights before export. The ONNX Runtime GenAI builder converts the merged model to INT4 CPU format. The base model is distributed under Apache-2.0; its source URL, attribution and license text are included in the model bundle. PAC does not claim the original base weights or architecture as proprietary. After conversion, CI loads the INT4 directory through the pinned ONNX Runtime GenAI Python CPU runtime, generates from a PAC-style chat prompt and validates the returned turn schema before publishing model artifacts. The Windows Forge job also runs a conditional JUnit smoke test that extracts the embedded resources, loads ONNX Runtime 1.26.0 and GenAI 0.20.0 through the Java/JNI classpath, generates a PAC turn and validates its exact JSON schema. These checks are build-time runtime smoke tests; live Forge gameplay remains a separate verification.

The fine-tune target is informal English speech between individual tribe members, not assistant-style explanations. It covers scouting, camp choices, ordinary daily life, resources, disagreement, uncertainty, requests, cooperation, warnings and apologies. The corpus now contains 529 authored PAC situations with 335 NONE, 66 FOLLOW_SPEAKER, 64 STOP and 64 COLLECT_VISIBLE_ITEM labels. This remains a bounded experiment rather than a reliable policy. Validation is stratified by action, incoming-versus-initiative mode, and expected initiative speech-versus-silence; the held-out report includes JSON/schema validity, exact action accuracy, per-action precision/recall/F1 and macro-F1. The action-and-interaction-stratified holdout separates single-turn incoming, contextual incoming and proactive speech/silence. The corpus adds 96 grounded incoming multi-turn examples, balanced at 24 per action label. Contextual incoming quality is reported independently with a minimum of 12 held-out examples, 60% schema validity, 60% non-empty replies and 50% unique replies. These remain minimum gates, not high-confidence estimates. Training applies inverse-frequency per-example loss weights so all four represented action classes contribute equally to total supervised loss. The NONE class's share is divided across its dialogue groups so incoming replies, contextual replies and proactive initiative all receive supervision. All target JSON places the action field first; its action-label tokens receive 3x cross-entropy weight so long natural replies do not dominate the short decision field. The per-group weights and action-token loss multiplier are included in the fine-tuning report. The CI gate requires at least 50% exact action accuracy, 0.23 macro-F1, at least two correct predictions per non-NONE class in the six-example action holdouts, a valid proactive schema rate of at least 50%, at least one spoken proactive reply, at least 50% proactive silence recall and at least 50% proactive silence precision; this rejects a degenerate always-NONE policy but is not a substitute for a larger validation set. The workflow saves up to three generated samples per action and interaction mode for inspection. The initiative set contains 48 grounded conversation openers and 36 [SILENCE] targets for cases with no useful new observation. The added everyday peer dialogue set brings the concise NONE-reply count to at least 35 replies of 12 words or fewer; this is a style floor, not a claim that every reply should be short.

Each reply prompt includes VISIBLE_COLLECTIBLE_ITEM, computed from the same line-of-sight, range and inventory-capacity checks used by the collection controller. The model may propose COLLECT_VISIBLE_ITEM only when this field names an available visible target; the server re-checks visibility and capacity before issuing the movement intent.

The Forge runtime is in-process ONNX Runtime GenAI Java/JNI. There is no local HTTP server, hosted API or separate model program. The combined CI workflow downloads the pinned ONNX Runtime GenAI source, builds its Java binding/native Windows libraries against ONNX Runtime 1.26.0, fine-tunes SmolLM2, exports INT4 CPU model files and embeds the complete model directory and runtime classes into the Forge JAR. The first `/pac language load` extracts the model directory to `config/pac/smollm2-135m-instruct-int4-cpu`; a complete user-provided directory there remains an override. Embedded model manifests record SHA-256 for every file, so a newer JAR refreshes changed weights, detects missing files and recognizes added or removed bundle contents instead of treating matching filenames as proof that the installed model is current.

Each generation receives the subject's own memories, evidence-based beliefs, active questions, relationship estimate, current activity, inventory, nearest visible collectible item, shared camp-plan summary and recent dialogue history. The last eight dialogue turns are stored in that subject's NBT. Prompt construction preserves the newest complete earlier turns within a 520-character budget, renders them in chronological order and excludes the current incoming message from the prior-history field. Incoming speech is deduplicated by its message UUID across inference retries, and generated lines enter history only when they are actually emitted through the speech network. NBT schema 1 histories remain loadable. Conversation history, relationship estimates, autobiographical memory and the predictive model's recurrent state are not shared between tribe members. The visible-surface repetition cache and newly learned surface-relation keys include the dimension ID as well as block position, preventing coordinate collisions between dimensions. Older surface-cache NBT entries without a dimension field are assigned to the dimension in which the subject is loaded.

The earlier PAC byte-GRU remains an experimental from-scratch language research model under `native-model/src/pac_rpcm/language.py`. It is not the live dialogue backend because evaluation showed its generated conversation was not yet reliable. Keeping the experiment does not make it equivalent in quality to the fine-tuned SmolLM2 backend.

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

## Observed recipe learning and player-mediated execution

The live non-GUI demonstration path listens for a successful vanilla `PlayerEvent.ItemCraftedEvent`. The event exposes the actual crafting grid before vanilla consumes its ingredients, so PAC resolves the matching recipe through the active server RecipeManager. Each living subject within eight blocks that can currently see the crafting player through its 80-degree visual cone and a clear line of sight records that recipe ID in its own private autobiographical memory. Recipes that cannot fit the subject's supported 2x2 crafting grid are not taught. Subjects that already know the recipe do not create duplicate discovery memories. No subject inventory or hidden recipe catalogue is exposed to the player or learner.

This gives subjects individual, observation-based recipe knowledge rather than a shared recipe book. `/pac craft <subject> <recipe-id>` remains a player-triggered server-side execution test for a recipe that subject has personally observed. The execution service uses only that subject's inventory, matches actual ingredients against the current RecipeManager, computes output and remaining container items before changing anything, and refuses the craft without mutation if the inventory cannot contain the full result. Learned recipe memory persists with the subject's NBT. Autonomous selection of which recipe to craft, when to craft, and whether the result is useful remains a separate behaviour task; the command is not evidence that the NPC has chosen that goal.

## Individuality and knowledge isolation

A shared base architecture is not a shared mind. Each subject must have its own recurrent state, autobiographical memory, social beliefs, affective history and personal adaptation.

The shared model weights may define common initial sensorimotor capabilities, but each subject receives independent recurrent state and associative memory. Subject-specific learning must not silently change another subject's knowledge. Any knowledge another subject learns must reach the others through observed demonstrations, communication or other explicitly perceived evidence.

The common initial model may learn generic sensorimotor regularities in controlled training environments, but it must not be preloaded with Minecraft technology knowledge such as hidden recipes, ore locations or a technology tree.

## Language boundary

Live in-game dialogue uses SmolLM2-135M-Instruct, fine-tuned by PAC with LoRA on the 481 examples in native-model/datasets/language/. The merged weights are exported to INT4 CPU ONNX Runtime GenAI and run inside Forge without a separate model server. The base model is Apache-2.0 and its attribution/license are bundled. Generated in-game dialogue remains English-only. The PAC byte-GRU is a separate from-scratch research experiment, not the live model.

The Java prompt includes the individual subject's recent memories, evidence-based beliefs, active questions, relationship estimates, current activity, carried items, tribal plan evidence and recent dialogue. Each subject persists its own last eight conversational turns in entity NBT. Model weights are a shared starting capability, while private memories, conversation history and relationship state remain individual. The 481-example corpus is still modest. The new multi-turn holdout measures schema validity, spoken replies and reply diversity, but semantic grounding and dialogue quality still require live Forge evaluation.

PACBrain remains the distinct predictive/sensorimotor model. It has no text-generation head and is not currently the source of language-model weights.

## Consciousness boundary

No architecture, training loss, benchmark score, dialogue sample or behavioural imitation proves subjective experience. PAC can test integration, continuity, learning, self/world modelling, prediction, uncertainty, memory and flexible behaviour. Whether those properties entail phenomenal experience remains unresolved. Report mechanisms and evidence honestly; do not automatically declare the system conscious or automatically deny the possibility.

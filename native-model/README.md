# PAC Native Cognitive Architecture

This package contains PACBrain, the PAC-native recurrent language model, the PAC Lab voxel sandbox, and reproducible from-scratch training, evaluation and ONNX export pipelines.

## PACBrain v0.2

PACBrain contains separate learned encoders and recurrent states for self/body, visible world, central reticle and immediate action feedback.

Four streams compete for a limited global workspace. A bounded differentiable associative memory stores and retrieves latent episodes. Separate recurrent processes maintain self, world and integrated state. Prediction, uncertainty and surprise/salience heads learn from next-observation outcomes. Counterfactual prediction can compare several candidate motor actions without committing the subject's memory state.

The prediction head is residual: it starts at the persistence baseline and learns changes from action-conditioned evidence. Each subject receives an independent recurrent state and associative memory. Model weights may be shared as an initial capability, but autobiographical state and personal experience remain private.

This predictive subsystem is a research prototype. It does not prove subjective consciousness, generate natural-language text or yet select live Minecraft actions. The separate PAC-native language module is documented below.

## Experimental PAC byte-GRU language research

The `pac_rpcm.language` package contains an experimental two-layer byte-level GRU initialized and trained from scratch. It uses a PAC-authored reversible UTF-8 byte tokenizer with 259 token IDs, a reply-only supervision mask, a held-out dialogue split and a stateful ONNX exporter. The original PAC corpus is at `datasets/language/seed_dialogues.jsonl` and currently contains 529 situations, including 96 incoming multi-turn contexts balanced across four bounded action classes.

This model is retained as a PAC-owned research experiment. It is not the live Forge conversational backend because its generated responses did not meet the required dialogue-quality threshold during evaluation. A low validation loss or successful ONNX parity check is not proof that it can converse naturally.

To reproduce the experiment:

```bash
PYTHONPATH=src python -m pac_rpcm.language_training \
  --dataset datasets/language/seed_dialogues.jsonl \
  --output artifacts/pac_language_checkpoint.pt \
  --epochs 8 --batch-size 8 --sequence-length 1536 \
  --hidden-size 128 --layers 2 --device cpu
PYTHONPATH=src python -m pac_rpcm.export_language_onnx \
  --checkpoint artifacts/pac_language_checkpoint.pt \
  --output artifacts/pac_language_step.onnx \
  --manifest artifacts/pac_language_step.json
```

## Live compact dialogue backend

The live Forge dialogue system uses SmolLM2-135M-Instruct as a compact base model. PAC applies a LoRA supervised fine-tune using its original tribe-dialogue corpus, merges the adapter into the base weights and exports a CPU INT4 model directory with ONNX Runtime GenAI. The base model is Apache-2.0 and the license and source attribution are included in the embedded model bundle.

The workflow fine-tunes the model, evaluates held-out conversations, exports the GenAI model, builds the matching Java/JNI binding, and embeds both the model directory and runtime into the Forge JAR. Runtime generation uses the original tokenizer/chat template and GenAI KV-cache. No separate language server or hosted API is used.

Each subject supplies its own private memories, relationships, beliefs, activity and recent dialogue turns. The last eight turns are saved in that subject's NBT. Language prompts preserve the newest complete prior turns within a 520-character budget, in chronological order, excluding the current message from history. The base weights are a shared initial capability; individual conversation history and social knowledge remain isolated.

The corpus contains 529 authored situations: 335 NONE, 64 FOLLOW_SPEAKER, 66 STOP and 64 COLLECT_VISIBLE_ITEM. It includes 96 incoming multi-turn contexts, with 24 examples per action class. The held-out split separates ordinary incoming, contextual incoming and proactive-initiative prompts, while reporting structured-output validity, exact action accuracy and per-action precision, recall and F1. The 96 contextual incoming examples are split separately from single-turn replies and proactive speech/silence; their held-out report requires at least 12 examples, 60% valid schemas, 60% spoken replies and 50% unique replies. Training balances all action classes and separates NONE examples into ordinary incoming, contextual incoming, proactive speech and proactive silence so that multi-turn replies and initiative are not drowned out by routine messages. These are minimum gates on a still-small authored corpus, not strong statistical guarantees. The structured output preserves the action-first field order used in the successful full-corpus baseline: action, report_person, report_sentiment, reply. Incoming actions remain bounded to accepted immediate behavior, while declined or deferred requests remain NONE. Live decoding uses the same sampling settings as held-out evaluation (temperature 0.74, top_p 0.90, top_k 32, repetition penalty 1.08). Before the full CPU fine-tune, Actions runs a balanced 128-example, two-epoch preflight and stops early if a supported action or deliberate silence collapses. The corpus also includes at least 35 short everyday peer replies (12 words or fewer), 48 grounded proactive openers and 36 explicit silence cases for moments with nothing useful to add. This is a compact conversational prototype, not a claim of general reasoning or human-level language competence. Collection prompts now include the nearest currently visible, storable dropped item; the server revalidates it before moving. See [docs/LOCAL_SPEECH.md](../docs/LOCAL_SPEECH.md) and [docs/PAC_NATIVE_MODEL.md](../docs/PAC_NATIVE_MODEL.md).

## PAC Lab

The headless 3D voxel sandbox provides camera yaw/pitch control, a player-sized collision body, grounded acceleration and friction, air control, gravity, a jump arc, 0.6-block step attempts, collision-aware movement, an 80-degree horizontal visual field, occlusion-aware rays, a central reticle, a small material inventory, multi-step mining and face-based block placement. Walk and sprint speed caps are calibrated to 0.21585 and 0.2806 blocks per 20 Hz tick in the simulator; this is a training baseline, not proof that live Forge locomotion exactly matches a vanilla player.

The PAC Lab sensory schema v2 contains 128 observation features and 12 motor features. Each six-value ray uses five mutually exclusive flags (no hit, stone, wood, sand, ore) followed by a separate normalized distance. In schema v1, the ORE flag shared the distance slot; v1 datasets and checkpoints are therefore rejected and must be regenerated. The simulator's full world array is never sent to the learner.

PAC Lab now supports divider, cross, rooms, maze, open, stairs, parkour, low-ceiling and narrow-corridor families. The default curriculum trains on divider/cross/rooms/stairs/narrow and evaluates on disjoint maze/open/parkour/low-ceiling geometry. Each episode intentionally covers forward walking, strafing, sustained sprint, jump attempts, camera yaw/pitch movement and perception-conditioned interactions; stochastic exploration remains mixed in. The workflow now uses 48 training episodes and 24 held-out geometry episodes by default, with family identities stored in dataset metadata. The earlier schema-v1 run is historical only. After the schema-v2 correction, a 12-epoch OOD run reported MSE 0.025681 against a persistence baseline of 0.029058 on held-out maze/open layouts. This measures geometry transfer inside the simplified simulator, not Minecraft transfer or understanding.

## Install and test

Install the Python package and its CPU inference/export dependencies:

```bash
python -m pip install -e .
PYTHONPATH=src python -m unittest discover -s tests -v
```

The ONNX export test verifies the graph with ONNX Runtime and compares its outputs with PyTorch over sequential steps, including recurrent state and associative-memory updates.

## Generate experience

```bash
PYTHONPATH=src python -m pac_rpcm.sandbox --output artifacts/pac_experience.npz --episodes 48 --steps 64 --seed 43 --layouts divider cross rooms
PYTHONPATH=src python -m pac_rpcm.sandbox --output artifacts/pac_ood_evaluation.npz --episodes 20 --steps 64 --seed 1043 --layouts maze open
```

## Train PACBrain

```bash
PYTHONPATH=src python -m pac_rpcm.brain_training --dataset artifacts/pac_experience.npz --evaluation-dataset artifacts/pac_ood_evaluation.npz --output artifacts/pac_brain_checkpoint.pt --epochs 6 --batch-size 6 --device cpu
```

Training holds out complete episodes where possible and reports both model MSE and a persistence baseline. With an independent evaluation dataset, it also reports out-of-distribution scores. Declared map-family overlap is rejected. The checkpoint includes weights, optimizer state, dimensions, schema version, training metadata and evaluation metrics. A later run can resume both weights and optimizer state.

## Export one stateful JVM inference step

```bash
PYTHONPATH=src python -m pac_rpcm.export_onnx --checkpoint artifacts/pac_brain_checkpoint.pt --output artifacts/pac_brain_step.onnx --manifest artifacts/pac_brain_step.json
```

The ONNX graph accepts a single subject's current observation/action and its seven private state tensors. It returns the prediction outputs and updated recurrent/associative state. The accompanying JSON manifest records the exact schema version, names, data types and shapes.

The exporter validates the ONNX graph and compares ONNX Runtime outputs with PyTorch over several sequential steps. The workflow uploads the checkpoint, ONNX model, manifest and experience datasets as one versioned artifact.

## Load the model in Forge

The Forge build bundles the ONNX Runtime CPU Java dependency and native libraries. The ONNX file remains separate from the JAR. Its embedded custom metadata identifies PACBrain, inference-contract v1, schema v2, 128 observations, 12 actions, hidden size 128 and 32 memory slots. The Java loader rejects models whose metadata or tensor shapes do not match. Copy `pac_brain_step.onnx` from the `pac-brain-checkpoint` artifact into:

```text
config/pac/pac_brain_step.onnx
```

In a world, run:

```text
/pac brain status
/pac brain load
/pac brain test
/pac brain probe @e[type=pac:subject,limit=1]
/pac brain unload
```

Model loading is asynchronous on one bounded CPU worker. The runtime checks all schema-v2 input/output node names, tensor types and exact shapes. The Forge state container currently supports the default hidden size 128 and memory capacity 32. One subject cannot have two pending inference steps at once; the lock is released only after the result is committed to the same live subject UUID on the server thread or discarded as stale.

The `/pac brain test` command runs one zero-valued diagnostic inference on a temporary UUID and discards its output. The `/pac brain probe <subject>` command instead captures the selected subject's actual visual/body observation and previous executed action, runs one ONNX step, and commits the returned recurrent state only to that same live subject. It reports salience and workspace allocation. This is a manual one-step live inference probe; the Java behavior controller still controls movement and interaction.

**Loading the model is not the same as running it as the NPC brain.** Once loaded, the model receives one observation/action step per server tick for each living subject when its previous request has completed. The shared worker runs inference off-thread, and results commit to that subject's NBT state on the server thread. Backpressure skips a tick rather than allowing multiple recurrent steps for one UUID to overlap. The Java cognitive scaffold still owns movement and dialogue.

## Interact and demonstrate

```bash
PYTHONPATH=src python -m pac_rpcm.brain_lab --checkpoint artifacts/pac_brain_checkpoint.pt --output datasets/brain_demo.npz
```

The console accepts structured actions and reports prediction error, workspace allocations, recalled-memory magnitude and predictions for alternative actions. It is not natural-language conversation. The current model has no tokenizer, semantic language parser or text-generation head.

Commit recorded demonstrations inside `native-model/datasets/` and pass the repository path to the PAC Native Models Training workflow.

## Reproducibility

The separate GitHub Actions workflow runs tests, generates or loads perspective-limited experience, trains PACBrain, evaluates it on held-out geometry families, exports and verifies ONNX inference, and uploads a versioned artifact. Gradle compilation does not train or silently change model weights.

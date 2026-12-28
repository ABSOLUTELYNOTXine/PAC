# PACBrain — integrated cognitive architecture v0.2

## Design goal

PACBrain is the first integrated trainable architecture for persistent individual subjects in PAC. It is not a collection of independent scripted goals. Perception, body state, memory, prediction and action consequences are processed through a recurrent state that persists between observations.

This architecture is a research implementation. It is not proof or a claim of demonstrated subjective consciousness.

## Sensory decomposition

PAC Lab schema v2 carries 128 values:
- 0–16: body/self state and inventory;
- 17–106: fifteen six-value ray samples across an 80-degree horizontal field; each ray has five one-hot flags (no hit, stone, wood, sand, ore) and an independent normalized distance;
- 107–116: central reticle hit, distance, face and target category;
- 117–127: immediate action feedback and local state flags.

The motor packet has 12 values and represents movement, look, jump, mine, place, use, hotbar selection and sprint.

These channels are encoded separately. The full server world, unseen entities, hidden container contents and undiscovered recipes are not part of the observation.

## Internal architecture

### Self representation

A dedicated encoder and recurrent state process proprioception, inventory, health/food-like state and recent body feedback. It tracks the subject's changing body state through time.

### World representation

A dedicated encoder and recurrent state process only visible ray samples and reticle evidence, together with the motor action that was actually issued. This is the beginning of a learned model of the external environment.

### Global workspace

Four modality representations compete through learned attention scores:
1. self/body;
2. visible world;
3. central reticle;
4. immediate feedback.

A softmax bottleneck produces limited workspace allocation. The model also predicts which modality is likely to carry the most surprising information. The competition is learned and measurable rather than a list of hand-written priorities.

### Associative episodic memory

A bounded 32-slot key/value memory receives integrated recurrent states. Each new experience is written into a ring slot. Current state queries stored keys; a weighted value read is gated into current processing.

The memory is not a text transcript and does not contain omniscient world facts. It stores latent representations of experiences that entered the subject's sensory stream. Memory capacity, retrieval quality and interference require further experiments.

### Integrated recurrent state

A third recurrent process combines workspace, self representation, world representation and retrieved memory. The recurrent state persists between step calls. It can be exported/restored per subject, including all memory slots and the ring cursor.

### Prediction and uncertainty

The model predicts a residual change from the current 128-feature observation. Its output layer starts at zero, so initial predictions equal the persistence baseline; training must learn changes supported by action-conditioned experience. A learned variance head estimates predictive uncertainty. A salience head estimates total prediction surprise. A modality head estimates which sensory stream is likely to be surprising.

### Counterfactual action prediction

The predict_candidates method runs the current state against several candidate motor actions and predicts the resulting observation for each. It does not commit imagined states to the subject's memory.

This is a mechanism for comparing possible consequences. It is not yet an autonomous decision policy and does not contain a fixed list of life goals.

## Learning objective

PACBrain is trained from observation/action/next-observation sequences.

The objective combines:
- heteroscedastic next-observation prediction loss;
- a salience prediction loss derived from actual prediction surprise;
- a modality-surprise allocation loss;
- a global-workspace allocation loss.

The modality/workspace target is computed from which sensory groups had the largest prediction error in the next observation. These auxiliary targets come from trajectory data, not hand-authored labels for goals or knowledge.

The training pipeline holds out complete episodes when multiple episodes are available. It reports a persistence baseline that predicts the next observation will equal the current one. This prevents interpreting any falling training loss as meaningful progress without checking a simple baseline.

The standard PAC Lab workflow additionally trains on three geometry families (divider, cross and rooms) and evaluates on two excluded families (maze and open). Dataset metadata carries each family identity, and the trainer rejects overlap when both datasets declare it. After correcting the schema v1 ORE/distance channel collision and moving to schema v2, a fresh 12-epoch run reported OOD MSE 0.025681 against the persistence baseline 0.029058 on maze/open. This measures out-of-family layout transfer within the same simplified simulator. It does not establish transfer to arbitrary worlds, new physics or Minecraft.

## Individual identity and persistence

The architecture weights define a common starting capability. Each subject must have a distinct PACBrainState containing self recurrent state, world recurrent state, integrated recurrent state, private associative memory keys and values, memory occupancy and a write cursor.

The export_subject_state and restore_subject_state methods persist that state independently. Never point two subjects at the same mutable state object.

The shared base weights are frozen during ordinary world simulation. Personal adaptations, when added, must be stored per subject and must not silently update others. Social learning must occur through observations, demonstrations and communication.

## What is still missing

- Complete live Minecraft sensory/action parity. The Forge observation adapter and asynchronous ONNX inference are present, but mining, placement and item-use channels are not implemented, hunger is a fixed training-default feature, and only three hotbar selections are represented in schema v2.
- Schema v1 checkpoints/demonstrations are intentionally incompatible with v2 and must be regenerated.
- Full player-equivalent action parity in Minecraft. A persistent 41-slot subject inventory/equipment store and nine-slot hotbar exist, but the learned motor schema covers only three hotbar choices and does not yet control mining, placement, item use, armour or offhand selection.
- Reliable model-based action selection from counterfactual candidates.
- Long-term episodic consolidation and memory interference controls.
- A self/world model that learns robust concepts across varied environments.
- Social representations of specific individuals and relationship histories inside the learned architecture.
- Broad semantic and compositional language competence. The live Forge path now uses a compact fine-tuned SmolLM2 generator for bounded English turns and a small validated action vocabulary; this is not open-domain semantic understanding, and its held-out quality and live latency still require evaluation.
- Continual-learning safeguards and controlled per-subject adaptation.
- Evaluation on unseen layouts, new materials and real Minecraft trajectories.

The counterfactual prediction interface is present, but it must not be presented as autonomous agency. A separate compact SmolLM2 language runtime is integrated into Forge; it generates bounded English conversational turns and can propose only the validated actions FOLLOW_SPEAKER, STOP and COLLECT_VISIBLE_ITEM (or NONE). The model's multi-turn quality is under held-out evaluation and live Minecraft testing. Neither this language path nor the predictive PACBrain establishes broad natural-language understanding or autonomous decision-making.

## Hardware and runtime

The reference model uses 128-wide recurrent representations and 32 memory slots. This is intended to fit modest training and inference budgets. Training occurs outside the Forge server process; future Java inference must run asynchronously and must never block a Minecraft tick.

## Research boundary

A working recurrent network, memory, flexible behaviour or fluent language does not independently establish subjective experience. PAC evaluates implemented mechanisms and behavioural transfer while remaining careful about claims that cannot be directly measured.


## Reasoning Core integration (2026-12-28)

The Java PACReasoningCore is a separate per-subject subsystem integrated into PACMind. It tracks explicit world relations and provenance, weighted beliefs and contradictions, a self-capability estimate from action outcomes, bounded transitive deductions, competing hypotheses, epistemic goals and prediction-error reflections. Its state is saved in the subject NBT under reasoning_core. The Minecraft perception adapter currently submits visible-surface material relations only after visual-ray validation. The language interface receives a compact belief and goal summary; it does not become the reasoner. The core does not issue motor commands. See docs/PAC_REASONING_CORE.md for the implemented contract and limits.

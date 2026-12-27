# PAC Native Model — research specification 0.1

## Current truth

PAC does not currently contain a trained neural model or its own language model. The existing Java code is a hand-written cognitive scaffold: autobiographical events, simple affect variables, relationship records and a limited global workspace. It is not a learned model and is not evidence of consciousness.

## Design decision

PAC should not use a third-party pretrained LLM as its mind. The project should develop its own trainable cognitive architecture and model weights. This does not mean reimplementing Forge, Java, CUDA, tensor arithmetic or Minecraft. Existing engineering infrastructure may be used; the original work must be PAC's architecture, state representation, learning objectives, training process, weights and evaluation suite.

## Proposed architecture: Recurrent Predictive Cognitive Model (RPCM)

RPCM is a research name, not a validated theory of consciousness.

Each subject maintains a private, persistent recurrent state. The model receives structured sensory and internal evidence, updates its latent state, predicts near-future observations and action outcomes, and revises its world model when predictions fail.

### Input streams

- Visual evidence limited to the subject's 80-degree field and eye-origin line-of-sight.
- Aim evidence from the central reticle and exact block/entity hit.
- Body state: position, orientation, movement, held item, inventory and current action progress.
- World events actually observed or otherwise sensed by that subject.
- Social evidence: heard utterances, visible people, interactions and relationship history.
- Internal state: affect, retrieved memories, uncertainty and cognitive load.

No raw server-wide entity list, hidden inventory, undiscovered recipe table or complete loaded-chunk map may enter the model.

### Recurrent cognitive loop

1. Encode current evidence into a shared latent representation.
2. Integrate it recurrently with that subject's previous latent state.
3. Retrieve relevant episodic memories by content and context.
4. Predict plausible next observations and consequences of available body actions.
5. Compute prediction error and uncertainty.
6. Let surprise, personal relevance, affect and context compete for limited attention.
7. Make attended information available through the global workspace.
8. Generate revisable action proposals; the Minecraft body independently validates each proposal against current senses, inventory and game rules.
9. Learn from the observed result and store it in the subject's private history.

This is an engineering hypothesis. It is not known to create subjective experience.

## Individuality without a preset personality

The first tribe may share one base architecture for efficiency. Shared model weights do not mean shared memories or a hive mind.

Every subject has its own recurrent hidden state, autobiographical memory, social graph, affective history and persistent personal adaptation. Personal adaptations remain private. Personality is not loaded as a profile; it develops from different events, relationships and learned expectations.

## Learning from Minecraft

The model learns through grounded prediction and outcomes:

- Predict what follows a visible action.
- Compare prediction with the observed result.
- Detect repeated regularities in materials, tools and environments.
- Form and revise concepts from evidence.
- Store procedures only after learning or observing them.
- Transfer knowledge through demonstration, observation and communication, never instant global synchronisation.

For example, the model does not start with a built-in "flint axe recipe" concept. It may form representations of a sharp stone, a useful edge, a handle and a procedure if those properties are encountered and tested.

A small action/affordance vocabulary is necessary at the body interface, but it must not become a hard-coded life-goal tree.

## Training plan

1. Define the sensory/action protocol and reproducible simulator logs.
2. Train a small predictive model on action-observation sequences from controlled Minecraft test worlds.
3. Validate prediction, uncertainty, memory retrieval and transfer to unseen situations.
4. Add continual learning with bounded replay and subject-private adaptations.
5. Develop a separate small language faculty mapping internal semantic content to speech and incoming language back to structured hypotheses.
6. Test novel dialogue and grounded reference, not canned dialogue matching.

The language faculty is not the central mind. It runs asynchronously and only when communication is cognitively relevant.

## Hardware reality

The development machine has 16 GB RAM and an RTX 3050 Laptop GPU with 4 GB VRAM. This is enough to prototype a small custom recurrent/predictive network and run five lightweight Java cognitive states. It is not enough for comfortable local training of a large human-level language model from scratch. A small model can be trained for experiments; language competence will be limited by model size, data quality, training time and compute.

Do not silently substitute pretrained third-party weights when the custom model struggles. Report the limitation and measure it.

## Scientific gate

No architecture, training loss, benchmark score, dialogue sample or behavioural imitation proves subjective experience. Claims about consciousness require separate theoretical and empirical justification. PAC reports implemented mechanisms and behavioural results without presenting them as proof of phenomenal consciousness.

# PAC Native Model — RPCM research prototype

## Current truth

PAC now has two distinct things:

1. A hand-written Java cognitive scaffold: autobiographical events, simple affect variables, relationship records and a limited global workspace.
2. A first PAC-owned trainable neural component in native-model/: the Recurrent Predictive Cognitive Model (RPCM).

RPCM is initialized with random weights and trained from scratch. It does not load third-party pretrained model weights and is not a language model. This is a first learned component, not a complete mind and not evidence of subjective consciousness.

## Design rule: build the model, not the math stack

PAC owns its architecture, state representation, learning objectives, training code, weights and evaluation suite. We may use established tensor libraries to perform matrix operations and automatic differentiation. Rewriting CUDA or a mature tensor runtime would add engineering risk without making the cognitive architecture more original.

The training model currently uses PyTorch. The eventual Forge runtime must receive a compact exported model and run inference asynchronously; PyTorch itself will not run on the Minecraft server tick.

## RPCM v0.1 architecture

At each time step the model receives:
- a normalized observation vector representing only the subject's own current sensory evidence;
- a normalized motor-action vector representing the action taken from that observation.

The current PAC Lab schema is version 1: 128 observation features, 12 motor features and 128 recurrent hidden units. It is a provisional sandbox contract, not yet the final Forge sensory schema. The real Minecraft adapter must either implement this exact contract or increment the schema version and retrain/evaluate the model.

The model performs:

1. Observation encoding through a learned projection.
2. Motor-action encoding through a separate learned projection.
3. Recurrent integration using a GRU cell and the subject's previous latent state.
4. Prediction of the next observation vector.
5. Estimation of predictive log-variance.
6. Estimation of an attention/salience signal trained against observed prediction surprise.

The recurrent transition is:

    h_t = GRU(tanh(E_o(o_t) + E_a(a_t)), h_(t-1))

The predictive head estimates o_(t+1) from h_t. The uncertainty head estimates the expected error scale. The salience head estimates how surprising the next observation is likely to be.

The first objective is self-supervised predictive learning: the subject does not need a labelled list of goals or a hand-authored answer for every situation. Its prediction is compared with the next observation it actually receives.

## What RPCM does not do yet

- It does not choose high-level goals.
- It does not produce natural-language text.
- It does not perceive Minecraft directly until the sensory adapter is implemented.
- It does not yet retrieve episodic memories inside the neural network.
- It does not yet select motor actions using counterfactual rollouts.
- It does not yet run inside PACMind or maintain five separate runtime states in Minecraft.

The next model stages will add associative episodic retrieval, counterfactual action prediction, uncertainty-calibrated attention, and integration with the global workspace. A language faculty will be a separate PAC-native model, not the centre of cognition.

## Individuality and knowledge isolation

A shared base architecture is not a shared mind. Each subject must have its own recurrent state, autobiographical memory, social beliefs, affective history and personal adaptation.

To prevent a hive mind, subject-specific learning must not silently change another subject's knowledge. During a live world session the general base weights are frozen. Personal updates are stored per subject. Any knowledge another subject learns must reach the others through observed demonstrations, communication or other explicitly perceived evidence.

The common initial model may learn generic sensorimotor regularities in controlled training environments, but it must not be preloaded with Minecraft technology knowledge such as hidden recipes, ore locations or a technology tree.

## Sensory contract

The eventual observation encoder must receive only:
- visual samples from the 80-degree field with eye-origin occlusion checks;
- the central reticle's current hit result and exact hit face;
- proprioception and the player's equivalent body state;
- sound direction/intensity without magically identifying an unseen source;
- speech actually heard by that subject;
- action outcomes actually observed by that subject.

No world-wide entity list, hidden inventory, undiscovered recipe table, spectator-player data or full loaded-chunk map may enter a training sample.

## Training and evidence

native-model/tests includes a deterministic synthetic-dynamics smoke test. In the current local run, the toy predictive MSE fell from about 0.0626 to 0.00237 over 160 optimisation steps. This verifies only that the network can learn a simple synthetic transition rule. It is not Minecraft training, general intelligence, language competence or a consciousness test.

Real training begins only after Minecraft emits validated sensory/action trajectories. These logs must preserve each subject's perspective and identity and must not expose omniscient server data.

## Hardware reality

The development machine has 16 GB system RAM and an RTX 3050 Laptop GPU with 4 GB VRAM. This is adequate for experiments with a small recurrent predictive model and five private recurrent states. It is not adequate for comfortable local training of a large human-level language model from scratch. The first RPCM is intentionally small. Training can use CPU or a GPU-enabled PyTorch install; the inference engine must not stall Minecraft's server thread.

## Consciousness boundary

No architecture, training loss, benchmark score, dialogue sample or behavioural imitation proves subjective experience. We can test integration, continuity, learning, self/world modelling, prediction, uncertainty, memory and flexible behaviour. Whether those properties entail phenomenal experience remains unresolved. PAC should report evidence honestly rather than automatically declaring the system conscious or automatically denying the possibility.


## PAC Lab and experience collection

The repository now contains a small headless 3D voxel sandbox. It provides approximate player-like movement, collision, an 80-degree horizontal visual field, ray-based occlusion, a central reticle, multi-step mining and reticle-based block placement.

Its 128-feature observation packet contains only body/proprioceptive state, current visible ray samples, central reticle information, inventory and local action feedback. The simulator's full voxel array is not provided to the learner.

The lab is a controlled sensorimotor training environment, not a Minecraft emulator. It can teach generic movement, collision and voxel-interaction dynamics. Real Minecraft concepts and mod-specific affordances must later be learned from perspective-limited trajectories collected by the Forge adapter.

A human can provide structured demonstrations through the PAC Lab command interface. This is not natural-language conversation: the current RPCM has no tokenizer, semantic language encoder or text-generation head. Demonstrations become observation/action trajectories, not manually injected facts.

## Reproducible training

The PAC Native Model workflow now:
1. runs unit tests;
2. generates fresh sandbox episodes;
3. trains RPCM on 80% of episodes;
4. evaluates on held-out episodes;
5. saves a checkpoint and the dataset as a GitHub Actions artifact.

A later manual workflow run can resume a checkpoint from a previous successful run by providing its run ID. This makes training reproducible and versioned without making Gradle compilation nondeterministically modify weights.

The current simulator data is generic training experience, not a source of Minecraft technology knowledge.

# Prototype roadmap

## 0.1 — Cognitive substrate and communication

- [x] Persistent individual identity
- [x] Structured autobiographical episodes
- [x] Relationship learning from interactions
- [x] Continuous affect and history-dependent loss
- [x] Limited global workspace with competition and decay
- [x] Irreversible living-world death contract
- [x] Local speech transport and individual speech memory
- [x] Spectator exclusion at visual-target and local-speech boundaries
- [ ] Subject entity and full mind persistence integration
- [ ] End-to-end Forge runtime test

## 0.2 — Player-equivalent subject body

- [ ] Exactly five subjects in the first tribe
- [ ] Custom humanoid body with player-like model, animations and skin rendering
- [ ] Player-equivalent inventory: hotbar, main inventory, armour and offhand
- [ ] Health, hunger, saturation, armour, item durability and item-use parity
- [ ] Real crafting operations with human-paced action duration
- [ ] Variable cognitive/action latency and interruptible ongoing actions
- [ ] Persistent unique skin assignment per subject

## 0.3 — Grounded perception and action

- [x] Pure 80-degree visual-cone geometry and unit tests
- [x] Central reticle block ray and adjacent placement-cell calculation
- [x] Central reticle entity targeting with block-occlusion check
- [x] Spectator entities rejected by perceptual eligibility
- [ ] Integrate reticle targeting with the subject body and real BlockItem placement validation
- [ ] Eye-position line-of-sight tests for all sensed entities and blocks
- [ ] Strict rule: all world targets must be currently visible and centred before interaction
- [ ] No hidden-entity enumeration or unseen world-state leakage into cognition
- [ ] Hearing provides only a directional cue unless source is visually acquired
- [ ] Local memory map from previously observed spaces; no omniscient pathfinding
- [ ] All world actions validated on the server thread

## 0.4 — Limbo world

- [x] One bedrock layer beneath a white-concrete walking surface
- [x] Safe Limbo arrival position
- [x] Server-side finite bounds and no-return travel guard
- [x] Barrier-backed visible perimeter
- [x] Deterministic central hall, side rooms and corridor loop for new chunks
- [x] Limbo residents retain movement and local speech
- [ ] Persistence and in-game transfer/movement tests
- [ ] Verify lighting and chunk generation in a real world

## 0.5 — PAC Native Model

- [x] First trainable recurrent predictive core initialized from random weights
- [x] Action-conditioned next-observation prediction
- [x] Predictive uncertainty and surprise/salience heads
- [x] Synthetic learning smoke test showing reduced prediction error
- [x] Versioned 128-feature observation and 12-feature action schema
- [x] Headless 3D voxel PAC Lab with 80-degree vision and line-of-sight ray samples
- [x] Central-reticle mining and block placement in the sandbox
- [x] Perspective-limited sensorimotor episode generator
- [x] Held-out evaluation and versioned model checkpoint
- [x] Training workflow with checkpoint artifact and resume support
- [x] Structured human demonstration console
- [ ] Validate learning across held-out seeds and unseen sandbox layouts
- [ ] Build the real Forge sensory/action adapter using the same schema
- [ ] Add subject-private recurrent runtime state and personal adaptation
- [ ] Add associative episodic memory retrieval and consolidation
- [ ] Add counterfactual action-outcome prediction without a hard-coded goal tree
- [ ] Develop a separate PAC-native language faculty
- [ ] Evaluate transfer to novel environments and interactions

## 0.6 — Cultural accumulation

- Discover tool affordances through grounded experiments.
- Represent skills and practices as knowledge acquired from experience.
- Share knowledge through observation, demonstration and language.
- Preserve individual differences; never synchronise the tribe's minds.

## Research gate

A successful build, fluent speech, or survival performance does not prove subjective experience. Every cognitive milestone needs reproducible tests, internal diagnostics and explicit evidence limits.

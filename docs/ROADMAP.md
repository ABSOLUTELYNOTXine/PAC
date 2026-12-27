# PAC development roadmap

## 0.1 — Cognitive substrate and communication

- [x] Persistent identity and structured autobiographical scaffold
- [x] Relationship records and continuous affect scaffold
- [x] Local speech transport and private speech-memory events
- [x] Spectator exclusion at current visual-target and local-speech boundaries
- [x] Registered observation-only subject entity with an independent PACMind saved in entity NBT
- [x] `/pac spawn` command creates up to five persistent subjects; initial client renderer registered
- [ ] End-to-end Forge runtime verification in a live client/server world
- [ ] Complete player-equivalent mind persistence integration with trained PACBrain state

## 0.2 — PAC Lab and RPCM

- [x] Versioned 128-feature observation / 12-feature motor schema
- [x] 80-degree voxel ray vision and occlusion
- [x] Central reticle, multi-step mining and face-based placement
- [x] Sensorimotor episode generator and human demonstration console
- [x] First trainable recurrent predictive model
- [x] Held-out evaluation and versioned checkpoint/optimizer resume
- [x] PAC Lab training workflow and checkpoint artifacts
- [x] Procedural multi-family maps and disjoint-family evaluation pipeline
- [x] OOD test: train on divider/cross/rooms; evaluate on excluded maze/open families (MSE 0.024044 vs persistence 0.027477, 12.5% lower)

## 0.3 — PACBrain integrated architecture

- [x] Separate learned self/body and visible-world encoders
- [x] Central reticle and action-feedback encoders
- [x] Competitive four-channel global workspace
- [x] Bounded associative episodic key/value memory
- [x] Separate recurrent self, world and integrated states
- [x] Predictive uncertainty and surprise heads
- [x] Modality-surprise allocation objective
- [x] Counterfactual candidate-action prediction interface
- [x] Per-subject recurrent/memory state export and restore
- [x] Train PACBrain against PAC Lab and compare with persistence baseline (48 × 64 actions, 12 epochs; held-out MSE 0.029475 vs persistence 0.034804)
- [x] First map-family generalisation evaluation (same simplified simulator; broader worlds and action sequences still pending)
- [ ] Build safe learned action selection from counterfactual predictions

## 0.4 — Player-equivalent subject body

- [ ] Exactly five subjects in the first tribe
- [ ] Custom humanoid body with player-like model, animations and persistent skin
- [ ] Player-equivalent inventory, equipment, health and food state
- [ ] Real crafting/mining/placing with human-paced action duration
- [ ] Strict 80-degree sensory adapter and central-reticle action validation
- [ ] No unseen-world leakage to cognition
- [ ] Forge adapter implementing sensory schema v1 or a versioned successor

## 0.5 — Social cognition and language

- [ ] Individual representations of other perceived subjects and players
- [ ] Social memory and relationship change from witnessed interactions
- [ ] PAC-native language encoder and text decoder
- [ ] Grounded reference: words link to personally perceived experiences
- [ ] Demonstration and communication-based knowledge transfer
- [ ] No shared private memory or hive-mind synchronisation

## 0.6 — Cultural accumulation and research

- Discover affordances and procedures through grounded experimentation.
- Learn tool and material regularities from observation and outcomes.
- Share practices through demonstration and speech.
- Evaluate transfer, uncertainty, memory consolidation and individual differences.
- Keep scientific claims about subjective experience separate from engineering milestones.

## Research gate

A successful build, fluent speech or survival performance does not prove subjective experience. Every milestone requires reproducible tests, held-out evaluation and explicit evidence limits.

# PAC — Proto-Artificial Consciousness

**Status:** research prototype exploring persistent, socially situated artificial subjects. The project does not claim to have demonstrated machine consciousness.

## Target
- Minecraft Forge 1.20.1, Java 17
- Five persistent subjects with player-equivalent bodies
- Strict 80-degree vision, central-reticle interaction and spectator invisibility
- Individual memory, affect and social learning
- Local communication and a bounded post-death Limbo dimension
- PAC-native trainable recurrent cognitive architecture

## Cognitive architecture

The repository contains the original RPCM predictive model and the newer integrated PACBrain architecture. PACBrain separates self/body, visible-world, reticle and action-feedback streams; uses a competitive global workspace and bounded associative memory; maintains separate recurrent self, world and integrated states; predicts future observations and uncertainty; and can compare counterfactual action outcomes.

Individual recurrent and memory state can be exported/restored independently. Model weights are trained in a separate reproducible pipeline, not during Gradle compilation.

## PAC Lab

The headless voxel sandbox supplies perspective-limited experience: player-like movement and collision, 80-degree ray vision, central-reticle mining and placement, and versioned observation/action trajectories. GitHub Actions trains and evaluates checkpoints and stores artifacts.

The sandbox is not a full Minecraft emulator. The Forge sensory/action adapter and player-equivalent subject body are still future work.

## Truth about status

PACBrain is a trainable architecture prototype, not a complete agent, language model or proof of subjective consciousness. It currently learns from simplified voxel trajectories. Its counterfactual interface predicts action outcomes but does not yet provide autonomous high-level decision-making.

See [docs/PAC_BRAIN_ARCHITECTURE.md](docs/PAC_BRAIN_ARCHITECTURE.md), [docs/PAC_NATIVE_MODEL.md](docs/PAC_NATIVE_MODEL.md), [docs/ROADMAP.md](docs/ROADMAP.md), and [native-model/README.md](native-model/README.md).

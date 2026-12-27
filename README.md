# PAC — Proto-Artificial Consciousness

**Status:** research prototype, not a claim of demonstrated machine consciousness.

PAC is an experimental Minecraft-based environment for studying persistent, socially situated artificial subjects. It is deliberately not a conventional NPC goal system.

## Initial target

- Minecraft Forge 1.20.1
- Java 17
- Five-subject first tribe
- Player-equivalent humanoid body and inventory
- Strict 80-degree visual field and central-reticle interactions
- Spectator players fully excluded from subject perception and local communication
- Individual persistent cognition and autobiographical memory
- Local speech transport and private speech perception memory
- Irreversible end of living-world life with active continuity in a bounded Limbo dimension
- A PAC-native trainable recurrent predictive model, developed from scratch
- PAC Lab: a perspective-limited 3D voxel sensorimotor training environment

## Important implementation truth

The Java cognitive scaffold is hand-written and is not itself a learned neural mind. RPCM is a PAC-owned trainable recurrent predictive component initialized with random weights. It has passed synthetic-dynamics learning tests and is now being connected to a separate voxel sandbox. It is not a language model and does not prove subjective consciousness.

## PAC Lab and training

The repository includes a headless voxel laboratory with an 80-degree visual field, occlusion ray samples, central-reticle targeting, movement, mining and block placement. It generates versioned observation/action trajectories. A separate GitHub Actions workflow trains/evaluates RPCM and uploads a checkpoint artifact. Training can resume from a previous checkpoint run. Gradle compilation never changes model weights.

The sandbox is not a full Minecraft emulator. Its data teaches generic sensorimotor predictions only. Real Minecraft knowledge requires a Forge sensory/action adapter that emits the same perspective-limited schema.

## First prototype scope

The current code contains a cognitive-state scaffold, local communication, central reticle targeting primitives, spectator-exclusion rules, a finite Limbo layout, RPCM and PAC Lab. Player-equivalent body integration, actual Minecraft crafting, the real Forge training-data adapter, autonomous language and live-world verification remain incomplete.

See [docs/FOUNDATION.md](docs/FOUNDATION.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PAC_NATIVE_MODEL.md](docs/PAC_NATIVE_MODEL.md), [docs/BODY_PERCEPTION_AND_ACTION.md](docs/BODY_PERCEPTION_AND_ACTION.md), [docs/LIMBO_WORLD.md](docs/LIMBO_WORLD.md), [docs/GRIEF_AND_LOSS.md](docs/GRIEF_AND_LOSS.md), [docs/COMMUNICATION.md](docs/COMMUNICATION.md), and [docs/ROADMAP.md](docs/ROADMAP.md).

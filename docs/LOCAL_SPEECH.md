# Local speech and embedded language generation

PAC speech is not a global server announcement.

LocalSpeech.deliver sends a line only to players who satisfy both conditions:

- same server level as the speaker;
- within 50 blocks and able to see the sky from their current block position.

This is a local text channel rendered in the player's chat HUD, not positional audio. Underground players do not receive it. A later audio implementation can reuse the same recipient filter.

## Compact dialogue model

Live in-game dialogue uses SmolLM2-135M-Instruct as a small pretrained base, fine-tuned by PAC with LoRA on original tribe dialogue. The merged PAC-adapted weights are exported to INT4 CPU ONNX Runtime GenAI format. The base model's Apache-2.0 license and attribution are included in the bundle. The earlier PAC byte-GRU remains an experimental from-scratch language research model, not the live production dialogue backend.

The model is embedded in the Forge JAR and runs locally through ONNX Runtime GenAI. The pinned Java API and Windows native libraries are built into the same artifact. There is no localhost language server, hosted API or separate background program. On first use, `/pac language load` extracts the model to `config/pac/smollm2-135m-instruct-int4-cpu`. A complete model directory already present there is respected as a local override.

The fine-tune targets informal conversational English from a tribe member, not assistant-style lectures or customer-support replies. Its original corpus covers camp plans, scouting, resources, food, weather, ordinary daily life, disagreements, uncertainty, requests, warnings and apologies. The current seed corpus contains 385 situations. It has 263 NONE examples and 40-42 examples per action-bearing class; that is a better training floor, but still an imbalanced small corpus, so robust open-domain understanding and long multi-turn conversation remain unproven. Forty new everyday exchanges add concise, varied peer speech; the corpus now also contains 24 grounded proactive conversation openers and 12 [SILENCE] examples for times when there is nothing useful to add. Incoming replies, proactive speech and proactive silence are kept separate in held-out evaluation. Training also divides the NONE-class loss equally across those three modes so the ordinary incoming corpus cannot swamp initiative behaviour.

## Individual context and memory

Each prompt is built from that subject's own current activity, personal memories, evidence-based beliefs, active questions, tribal-plan summary, inventory and relationship with the speaker. Each subject stores the last eight dialogue turns and a separate bounded ledger of the last 64 transported message UUIDs in its own entity NBT. Retried or duplicated inbox messages do not create another hearing/social-memory event. An outgoing line enters the personal dialogue history and SPOKE experience only after at least one intended recipient actually receives it. This conversational history is separate for Ash, Flint and every other subject; it is not copied automatically between tribe members. A claim heard from a player remains a report to evaluate, not an automatically trusted fact.

The runtime supports:
- `/pac language status` to inspect the local model;
- `/pac language load` to load the embedded model;
- `/pac language test` to check structured generation.

Generated in-game dialogue is English-only in this model configuration. Names, UI text and item labels also remain English.

# Local speech and embedded language generation

PAC speech is local, dimension-scoped and attenuated by distance and solid-block occlusion. It is not a global server announcement.

## Speech delivery

- PAC-to-player and PAC-to-PAC speech is limited to the same server level.
- The nominal speech radius is 50 blocks. Distance reduces signal strength, and each solid collision obstruction along the direct sound ray reduces it further.
- Sky visibility is not required. Underground and indoor players can receive speech when the distance and occlusion estimate is sufficient.
- Spectators are excluded from speech participation.
- Directed replies are delivered only to the addressed player in close face-to-face range.
- Speech is rendered as text in the player's chat HUD, not positional audio. The audibility calculation is a gameplay estimate, not a physical sound simulation.

## Compact dialogue model

Live in-game dialogue uses SmolLM2-135M-Instruct as a compact pretrained base model. PAC fine-tunes it with LoRA on the original tribe-dialogue corpus and exports the merged weights as an INT4 CPU ONNX Runtime GenAI model. The corpus currently contains 529 authored situations: 337 `NONE`, 64 `FOLLOW_SPEAKER`, 64 `STOP` and 64 `COLLECT_VISIBLE_ITEM`. It includes 96 incoming multi-turn contexts, balanced at 24 per action, plus 48 grounded proactive openers and 36 deliberate `[SILENCE]` examples. The dataset and evaluation gates are still small-scale evidence, not a guarantee of broad language understanding.

The base model is Apache-2.0; its attribution and license are included in the embedded model bundle. The earlier PAC byte-GRU remains a separate from-scratch research experiment, not the live dialogue backend.

The model is embedded in the Forge JAR and runs inside the Minecraft process through ONNX Runtime GenAI. Its pinned Java API and Windows native libraries are built into the same Forge artifact. There is no localhost language server, hosted API, Python installation or separate background program. On first use, `/pac language load` extracts the model to `config/pac/smollm2-135m-instruct-int4-cpu`. A complete model directory already present there is respected as a local override.

Use:
- `/pac language status` to inspect whether the embedded model is loaded;
- `/pac language load` to load or extract the model;
- `/pac language test` to run a structured generation diagnostic.

Generated in-game dialogue, PAC-authored names, UI labels and item labels are English-only.

## Individual context and memory

Each subject's prompt is built from that subject's current activity, personal memories, evidence-based beliefs, active questions, tribal-plan evidence, carried inventory and relationship with the speaker. Each subject stores its own recent dialogue turns and a bounded ledger of transported message UUIDs in entity NBT. Retried or duplicated inbox messages do not create another hearing/social-memory event. An outgoing line enters personal dialogue history and the subject's spoken experience only after at least one intended recipient actually receives it. Ash's conversational history is not automatically copied to Flint or any other subject. A claim heard from a player remains a report to evaluate, not an automatically trusted fact.

## Current limitations

The embedded model can generate open-domain conversational text, but that is not the same as grounded semantic understanding. Reference resolution, unfamiliar instructions, hallucination resistance and multi-turn coherence still require live Forge evaluation. The bounded action vocabulary is limited to following the actual speaker, stopping, collecting one currently visible dropped item, or taking no action. It does not yet provide unrestricted planning or arbitrary inventory interaction.

The local speech channel is a text-HUD gameplay system with a simple distance-and-occlusion estimate. It is not a voice/audio implementation.
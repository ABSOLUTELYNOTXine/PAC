# PAC communication substrate

## Channels

Speech is local, dimension-scoped and based on estimated audibility, not global server broadcast.

- PAC-to-PAC utterances are heard by active PAC subjects in the same dimension when within the local speech radius and not acoustically isolated by too many solid-block obstructions.
- PAC-to-player utterances use the same distance-and-occlusion estimate. Nearby players can hear a subject indoors or underground.
- Player chat reaches nearby PAC subjects through the same acoustic filter. The sender and listener do not need sky access or visual line of sight.
- The current acoustic model is deliberately simple: distance attenuates the signal, and each solid collision obstruction reduces it further. This is a gameplay-level audibility estimate, not a physical sound simulation.
- Spectators are observers, not participants: PAC subjects do not receive their chat and they do not receive PAC local speech.
- Limbo residents communicate only with entities in their own dimension. Messages do not bridge the living world and Limbo.
- PAC subjects can initiate a directed greeting to one nearby audible subject. UUID ordering selects one initiator per pair, and the recipient may send one directed reply. Pairwise cooldowns prevent repeated greeting loops.
- A subject's ordinary-world death ends its participation in the living-world speech channel, but does not disable communication inside Limbo.
- Pending messages are stored in each listener entity's persistent NBT inbox until its cognitive runtime drains them.
- When a player message reaches multiple subjects, only the nearest subject that can actually hear the message is eligible to answer.

## Perception, memory and social updates

An utterance carries its speaker identity, optional addressee, pragmatic act and actual text. It is not automatically accepted as truth. The listener receives a communication event in its own timeline, stores the speaker-specific utterance and updates its own social estimate.

Pragmatic labels provide only weak evidence. Greetings and offers may provide a small positive social signal; warnings and disagreement are not automatically treated as friendly. Reliability begins neutral and must be changed by further evidence rather than being inferred from the mere fact that someone spoke.

The first dialogue faculty can respond to a limited set of Russian and English prompts, retrieve earlier messages from the same speaker, and answer basic environment questions from recent surface observations that the subject itself perceived. It does not yet provide open-ended semantic understanding or natural-language generation.

## Current limitations

The dialogue layer is still a lexical prototype with a small response policy. It is not a general language model, and a coherent reply does not by itself show understanding. The next language milestone needs compositional meaning, reference resolution to personal memories and current perceptions, and evaluation on unseen paraphrases and multi-turn conversations.

Inference-heavy language processing must not block the Minecraft server tick. A future shared inference service should be invoked only when a subject has something worth saying, rather than creating one model per subject or running a language request every game tick.

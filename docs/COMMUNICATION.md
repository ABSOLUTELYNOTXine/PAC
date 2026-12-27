# PAC communication substrate

## Channels

Speech is local, dimension-scoped and based on estimated audibility, not global server broadcast.

- PAC-to-PAC utterances are heard by active PAC subjects in the same dimension when within the local speech radius and not acoustically isolated by too many solid-block obstructions.
- PAC-to-player utterances use the same distance-and-occlusion estimate. Nearby players can hear a subject indoors or underground.
- Player chat reaches nearby PAC subjects through the same acoustic filter. The sender and listener do not need sky access or visual line of sight.
- The current acoustic model is deliberately simple: distance attenuates the signal, and each solid collision obstruction reduces it further. This is a gameplay-level audibility estimate, not a physical sound simulation.
- Spectators are observers, not participants: PAC subjects do not receive their chat and they do not receive PAC local speech.
- Limbo residents communicate only with entities in their own dimension. Messages do not bridge the living world and Limbo.
- A subject can initiate a directed greeting to one nearby audible subject. UUID ordering selects one initiator per pair, and the recipient may send one directed reply. Pairwise cooldowns prevent repeated greeting loops.
- A subject's ordinary-world death ends its participation in the living-world speech channel, but does not disable communication inside Limbo.
- Pending messages are stored in each listener entity's persistent NBT inbox until its cognitive runtime drains them.
- When a player message reaches multiple subjects, only the nearest subject that can actually hear the message is eligible to answer.

## Perception, memory and response

An utterance carries its speaker identity, optional addressee, pragmatic act and actual text. It is not automatically accepted as truth. The listener receives a communication event in its own timeline, stores the speaker-specific utterance and updates its own social estimate.

Pragmatic labels provide only weak evidence. Greetings and offers may provide a small positive social signal; warnings and disagreement are not automatically treated as friendly. Reliability begins neutral and must be changed by further evidence rather than inferred from the mere fact that someone spoke.

The first dialogue faculty recognises a small set of English and Russian input phrases, retrieves some earlier messages from the same speaker, and answers basic environment questions from recent surface observations that the subject itself perceived. All PAC-authored speech is English. The response layer is still lexical; it does not yet provide open-ended semantic understanding or natural-language generation.

## Current limitations

The dialogue layer is a small response policy, not a general language model. Its intent routing and reply grounding need evaluation on unseen paraphrases, contradictory statements and multi-turn conversations.

Inference-heavy language processing must not block the Minecraft server tick. A future shared inference service should be invoked only when a subject has something worth saying, rather than creating one model per subject or running a language request every game tick.

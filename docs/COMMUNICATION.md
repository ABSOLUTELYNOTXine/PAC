# PAC communication substrate

## Channels

Speech is local, dimension-scoped and based on estimated audibility, not global server broadcast.

- PAC-to-PAC utterances are heard by active PAC subjects in the same dimension when within the local speech radius and not acoustically isolated by too many solid-block obstructions.
- PAC-to-player utterances use the same distance-and-occlusion estimate. Nearby players can hear a subject indoors or underground.
- Player chat reaches an audible PAC subject through the same acoustic filter up to the 48-block acquisition range. The sender and listener do not need sky access or visual line of sight. Hearing is not permission to answer from that distance: the subject must turn, approach and establish close visual contact first.
- The current acoustic model is deliberately simple: distance attenuates the signal, and each solid collision obstruction reduces it further. This is a gameplay-level audibility estimate, not a physical sound simulation.
- Spectators are observers, not participants: PAC subjects do not receive their chat and they do not receive PAC local speech.
- Limbo residents communicate only with entities in their own dimension. Messages do not bridge the living world and Limbo.
- A subject can initiate a directed greeting to one nearby audible subject. UUID ordering selects one initiator per pair, and the recipient may send one directed reply. Pairwise cooldowns prevent repeated greeting loops.
- A subject's ordinary-world death ends its participation in the living-world speech channel, but does not disable communication inside Limbo.
- Pending messages are stored in each listener entity's persistent NBT inbox until its cognitive runtime drains them.
- When a player message reaches multiple subjects, an explicitly named subject is selected when present; otherwise the nearest subject that can actually hear the message is eligible to answer.
- A direct message owns the recipient's attention and preempts unrelated wandering. Peer-initiative speech is suppressed while that contact is pending or a language request is running.

## Perception, memory and response

An utterance carries its speaker identity, optional addressee, pragmatic act and actual text. It is not automatically accepted as truth. The listener receives a communication event in its own timeline, stores the speaker-specific utterance and updates its own social estimate.

Pragmatic labels provide only weak evidence. Greetings and offers may provide a small positive social signal; warnings and disagreement are not automatically treated as friendly. Reliability begins neutral and must be changed by further evidence rather than inferred from the mere fact that someone spoke.

The live dialogue path uses a separate local Qwen3-1.7B GGUF model served by llama.cpp on loopback. The prompt is conditioned on the recipient's current activity, inventory summary, relationship with the speaker and recent personal memories. English and Russian output can be selected independently of the English-only UI and entity labels. The model is a shared pretrained language capability, not a PAC-native language model and not yet trained on each subject's own lived conversations.

Speech routing still has a deliberately narrow action layer: addressed messages trigger visual acquisition and approach; clearly phrased offers such as "take this" can transfer the speaker's held stack after mutual contact; a small set of "come here" phrases are marked as requests. Arbitrary paraphrase-to-action planning is not yet implemented. The local model must be running for natural-language replies. Use `/pac language test` to check the local endpoint; `/pac language status` reports configuration, not connectivity.

## Current limitations

The pretrained local model can generate open-domain conversational text, but this is not the same as grounded semantic understanding. Its ability to resolve references, interpret unfamiliar instructions, avoid hallucination and maintain multi-turn coherence still needs live evaluation. PACBrain has no tokenizer or text-generation head and does not currently control actions.

Language generation runs asynchronously through one bounded local worker. A request is limited to one in-flight generation per subject. If transport fails, the utterance is retained for a bounded retry instead of being silently consumed. The transport uses HTTP/1.1 and retries once with a fresh client after an I/O failure.

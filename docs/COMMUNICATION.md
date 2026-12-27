# PAC communication substrate

## Channels

Speech is local and dimension-scoped, never a global server broadcast.

- PAC-to-PAC utterances are perceived by active PAC subjects in the same dimension within 50 blocks.
- PAC-to-player utterances in the living world are shown only to players within 50 blocks who are above ground and have sky access from their position.
- Player chat is delivered to nearby PAC subjects only when the player is above ground and within 50 blocks.
- Spectator players are excluded from both directions: PAC cannot receive their chat as perceived speech, and they do not receive PAC's local lines.
- Limbo residents may communicate with other Limbo residents in their own dimension. They cannot use Limbo speech to contact the living-world tribe.
- A subject's ordinary-world death ends its participation in the living-world speech channel, but does not disable communication inside Limbo.
- Pending messages are stored in each listener entity's persistent NBT inbox until its cognitive runtime drains them.

## Perception and memory

An utterance carries its speaker identity, optional addressee, pragmatic act and actual text. It is not automatically accepted as truth. The listener receives a communication event in its own timeline and gives it an attention value based on whether it was addressed to them and on the pragmatic act. The listener's own cognition must interpret it.

## Important current limitation

The current implementation provides local transport and perception memory only. It does not generate autonomous language. The code has no language model, semantic parser or dialogue policy. We deliberately do not fill chat with canned phrases and call that human-like communication. A future language faculty should be shared as an inference service, called only when a subject has something worth saying, rather than one model per subject or one request per game tick.

The current speech filter still treats terminal subjects as inactive; it must be revised so that Limbo residents can communicate locally without leaking messages back to the living world.

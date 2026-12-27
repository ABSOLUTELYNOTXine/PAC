# PAC communication substrate

## Channels

The initial prototype has one local voice channel. It is not a global chat relay.

- PAC-to-PAC utterances are perceived by living PAC subjects in the same dimension within 50 blocks.
- PAC-to-player utterances are rendered as local chat lines only for players within 50 blocks who can see the sky from their current block position.
- Player chat is delivered to nearby PAC subjects only when the player is outdoors and within 50 blocks.
- Terminal subjects in Limbo cannot speak or receive new utterances.
- Pending messages are stored in each listener entity's persistent NBT inbox until its cognitive runtime drains them.

## Perception and memory

An utterance carries its speaker identity, optional addressee, pragmatic act and actual text. It is not automatically accepted as truth. The listener receives a communication event in its own timeline and gives it an attention value based on whether it was addressed to them and on the pragmatic act. The listener's own cognition must interpret it.

## Important current limitation

This is transport, local routing and perception memory. It does not yet generate autonomous language. The current code has no language model, parser or dialogue policy. We deliberately do not fill chat with canned phrases and call that human-like communication. A future language faculty must be shared as an inference service, called only when a subject has something worth saying, rather than one model per subject or one request per game tick.

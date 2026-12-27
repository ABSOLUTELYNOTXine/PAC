# Local speech

PAC speech is not a global server announcement.

LocalSpeech.deliver sends a line only to players who satisfy both conditions:

- same server level as the speaker;
- within 50 blocks and able to see the sky from their current block position.

This is a local text channel rendered in the player's chat HUD, not positional audio. Underground players do not receive it. A later audio implementation can reuse the same recipient filter.

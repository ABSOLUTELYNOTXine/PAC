# Local speech and PAC-native language

PAC speech is not a global server announcement.

LocalSpeech.deliver sends a line only to players who satisfy both conditions:

- same server level as the speaker;
- within 50 blocks and able to see the sky from their current block position.

This is a local text channel rendered in the player's chat HUD, not positional audio. Underground players do not receive it. A later audio implementation can reuse the same recipient filter.

## Language generation

The old Qwen/llama.cpp language-server path has been removed. PAC dialogue now uses the language model trained inside `native-model/`, with a PAC-authored byte tokenizer and recurrent architecture initialized from random weights. No external model endpoint or pre-trained weights are used.

The current seed corpus is deliberately small and the model is an early research baseline. It must not be mistaken for a finished natural conversational intelligence. Model loading and ONNX parity are technical checks; dialogue quality and semantic understanding require separate evaluation.

The exported model is `pac_language_step.onnx`. The Forge JAR contains it and extracts it to `config/pac` automatically. Run:

- `/pac language status`
- `/pac language load`
- `/pac language test`

Dialogue generation runs in the mod through ONNX Runtime. The subject-specific prompt is built from that subject's own current activity, personal memories, explicit beliefs and active questions, tribal plan summary, inventory and relationship with the speaker. These private memories are not copied into another subject's context by the language bridge.

The UTF-8 byte vocabulary can represent any Unicode input, but generated in-game dialogue is intentionally English-only. All current training examples and output evaluation target English.

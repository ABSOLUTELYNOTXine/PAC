# PAC-Rill integration contract

## Authority boundary

PAC's cognitive core remains authoritative for perception, memory, attention, affect, planning, social state, and action selection. PAC-Rill only converts a trusted context plus the current user message into natural-language output.

Never execute generated text as a Minecraft command. Never treat a generated claim as proof that the subject observed an object. The server-side controller must validate world facts and all actions independently.

## Five-subject runtime

Load one immutable model instance and create one RillSessionPool with max_subjects=5. Use stable PAC subject IDs as keys. Each session owns a separate recurrent state, turn counter, and deterministic sampling seed.

Save RillSessionPool.state_dict() with the world/subject save data. Restore it only with the same model version and matching model configuration. The state format is versioned and validates tensor shapes, devices, dtypes, and finite values.

## Trusted context

At each turn, PAC may supply a world_context string built exclusively from the subject's current, visibility-limited observations and relevant authorized memory. The context should be concise, explicit, and English.

Example:

    Visible: one oak tree, two stone blocks.
    Inventory: 3 oak planks.
    Known: the player asked about a shelter.
    Unknown: the player's destination.

Do not include objects outside the subject's perception. Do not make the language model responsible for deciding what is visible or remembered.

## ONNX step interface

The ONNX graph processes one token at a time:

| Input | Type | Shape |
|---|---|---|
| token_ids | int64 | [batch] |
| fast | float32 | [batch, width] |
| slow | float32 | [batch, width] |
| event | float32 | [batch, width] |
| ring | float32 | [batch, memory_window, width] |

Outputs are logits, next_fast, next_slow, next_event, and next_ring.

For one subject, batch=1. The host keeps that subject's four state tensors and feeds the next token with the returned state. For multiple subjects, keep independent states; do not accidentally carry a state from one subject to another.

The host must:
1. Encode the BOS/USER/SYSTEM/ASSISTANT protocol using the IDs in pac_rill.codec.
2. Feed input tokens in order, carrying state between calls.
3. Select only valid UTF-8 byte tokens while generating.
4. Allow END_MESSAGE and EOS only when no UTF-8 continuation byte is pending.
5. Feed the selected boundary token into the recurrent state.
6. Decode bytes strictly as UTF-8.
7. Validate factual claims against PAC's world state before showing or acting on them.

## Not yet implemented

This document is an integration contract, not a completed Forge integration. Java-side ONNX Runtime packaging, model loading, world-save persistence, thread scheduling, and in-game behaviour tests must be completed in the PAC Forge project before deployment.

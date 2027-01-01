# PAC-Rill integration contract

## Authority boundary

PAC's cognitive core is authoritative for perception, autobiographical memory, attention, affect, planning, social state, world simulation, and action selection.

PAC-Rill is only a speech renderer. The cognitive core decides whether to speak and supplies an explicit speech intent. If PAC decides that silence is appropriate, it must not call PAC-Rill. Do not ask the language model to choose a goal, decide an action, infer visibility, or invent facts.

Never execute generated text as a Minecraft command. Never treat a generated claim as proof that the subject observed an object. Server-side code validates world facts and all actions independently.

## Five-subject runtime

Load one immutable model instance and create one RillSessionPool with max_subjects=5. Use stable PAC subject IDs as keys. Each session owns a separate recurrent state, turn counter, and deterministic sampling seed.

Save RillSessionPool.state_dict() with the world/subject save data. Restore it only with the same model fingerprint/configuration and matching subject identities. Session snapshots validate state tensor shapes, devices, dtypes, finite values, generation settings, and model fingerprint.

## Speech-rendering contract

Call RillSessionPool.render(subject_id, speech_intent, user_text, world_context).

- speech_intent is required and is the communicative decision already selected by PAC's cognitive core.
- user_text is the current user message if it is relevant to the wording.
- world_context contains only current visibility-limited observations and authorized facts.
- Empty speech intent is rejected. If PAC chooses silence, do not call the renderer.
- Input/context must be ASCII. Output is printable ASCII plus tab/newline/carriage return.

The renderer's system instruction tells it to verbalize only the supplied intent and not add facts, memories, promises, or actions. This is a training/runtime contract, not proof that a tiny model will always obey it. The server must validate claims against the cognitive core's actual state.

## Trusted context

Example:

    Visible: one oak tree, two stone blocks.
    Inventory: 3 oak planks.
    Known: the player asked about a shelter.
    Unknown: the player's destination.

Do not include objects outside the subject's perception. Do not make the language model responsible for deciding what is visible or remembered.

## ONNX single-step interface

The ONNX graph processes one token at a time:

| Input | Type | Shape |
|---|---|---|
| token_ids | int64 | [batch] |
| fast | float32 | [batch, width] |
| slow | float32 | [batch, width] |
| event | float32 | [batch, width] |
| ring | float32 | [batch, memory_window, width] |

Outputs are logits, next_fast, next_slow, next_event, and next_ring.

The host keeps the four state tensors separately for every subject. It must:
1. Encode BOS/USER/SYSTEM/ASSISTANT using IDs in pac_rill.codec.
2. Feed input tokens in order while carrying state.
3. Select only allowed ASCII bytes for output.
4. Allow END_MESSAGE and EOS only after visible speech content.
5. Feed the selected boundary token into state.
6. Decode output as strict ASCII.
7. Verify factual claims and never execute generated text as an action.

## Not yet implemented

This contract is not a completed Forge integration. Java-side ONNX Runtime packaging, model loading, world-save persistence, task/thread scheduling, and in-game tests must be completed in the PAC Forge project before deployment.

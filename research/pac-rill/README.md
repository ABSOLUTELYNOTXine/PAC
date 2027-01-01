# PAC-Rill

Status: from-scratch research implementation; not yet a trained or validated production language model.

PAC-Rill is the compact language component for PAC. It does not own perception, autobiographical memory, needs, attention, planning, social state, world simulation, or Minecraft action selection. The PAC cognitive core remains authoritative.

No pretrained language weights, tokenizer vocabulary, distillation, external model, or fine-tuning are used. The model is initialized randomly and trained only from user-supplied text.

## Architecture

The internal codec supports UTF-8 bytes plus six control tokens. PAC training data, trusted world context, and generated in-game speech are deliberately restricted to ASCII English so Russian or other non-ASCII script output cannot leak into the game:

| ID | Token | Purpose |
|---:|---|---|
| 256 | BOS | Begin a document or conversation |
| 257 | EOS | End a conversation |
| 258 | USER | Begin a user message |
| 259 | ASSISTANT | Begin an assistant message |
| 260 | SYSTEM | Begin trusted controller-provided context |
| 261 | END_MESSAGE | End one message |

The model has a tied input/output byte embedding, a fast recurrent trace, a slow recurrent trace, an event trace, and a short recency ring. A learned predictor estimates the current byte embedding from the prior recurrent state. Its residual drives the event gate and also receives a small auxiliary prediction loss, so the predictor is trained rather than left as an ungrounded diagnostic.

The recurrent update operator is shared across a configurable number of microsteps. PACRillLM.step() handles one token and is the stable runtime/ONNX boundary. forward() is a PyTorch sequence convenience wrapper around that single-token operation.

These are implementation choices, not a claim that every component is unprecedented in the research literature.

## Default footprint

Default configuration: width 48, memory window 8, and 2 shared microsteps.

- 35,942 trainable parameters.
- 143,768 bytes of FP32 parameter storage, excluding serialization/runtime overhead.
- 2,112 bytes of FP32 recurrent state per subject.
- Five subject states require 10,560 bytes of recurrent state, excluding Python/runtime overhead.

INT8 storage is not implemented or claimed. The byte counts above are arithmetic parameter/state storage estimates, not the size of a complete running process. The trainer prints the actual parameter count for the selected configuration.

## Training data

No trained checkpoint or production corpus is bundled. A language model cannot learn PAC's intended conversational behaviour from architecture code alone.

Use JSONL for conversational data. Each physical line is one independent conversation with a messages array. Example:

    {"messages":[{"role":"user","content":"Where are you?"},{"role":"assistant","content":"Near the river."}]}
    {"messages":[{"role":"system","content":"The subject can see one oak tree."},{"role":"user","content":"What do you see?"},{"role":"assistant","content":"I can see an oak tree."}]}

Allowed roles are system, user, and assistant. Every content field must be a string. Each conversation becomes its own training document.

Alternatively, TXT files are accepted. Blank-line-separated paragraphs become independent documents. Plain text is useful for general language pretraining, but JSONL is preferred for PAC dialogue structure.

The trainer rejects non-ASCII corpus content, removes exact duplicate documents, requires at least two independent documents, and splits whole documents into train and validation sets. It never splits adjacent bytes from the same document across both sets. Keep validation conversations representative and free of near-duplicates from the training set.

Training data must be permission-cleared and must not contain private player data, secrets, or identifying information. PAC's user-facing corpus should be English. Include grounded observations, concise natural replies, uncertainty when facts are unavailable, corrections, refusals to invent world details, and varied social situations. Do not teach the model to invent Minecraft items or claim it sees objects absent from the supplied context.

See data/README.md and examples/format.jsonl.

## Install and train from random initialization

From research/pac-rill:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements-onnx.txt
    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 5000

The steps value is the total optimizer-update target. Training carries recurrent state across contiguous chunks of the same document and detaches the state at chunk boundaries (truncated backpropagation through time). It resets state between documents.

The trainer writes:

- checkpoints/pac-rill.pt: best inference checkpoint, selected by document-level validation cross-entropy.
- checkpoints/pac-rill.last.pt: resumable training checkpoint containing model weights, optimizer state, document cursor, recurrent state, shuffle state, and data/split fingerprints.

Resume the same run with:

    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 10000 --resume checkpoints/pac-rill.last.pt

The requested steps value is the total target count, not the number of additional updates. Resume rejects a changed corpus, train/validation split, model configuration, training hyperparameters, or compute-device type rather than silently continuing with mismatched state. A resume also requires the paired best inference checkpoint to remain available. Checkpoints are written atomically at evaluation intervals.

## Generate a response

    python -m pac_rill.generate --checkpoint checkpoints/pac-rill.pt --prompt "Hello."

Generation uses USER and ASSISTANT boundaries, stops at END_MESSAGE or EOS, and restricts output to printable ASCII plus tab/newline/carriage-return. ASCII is valid UTF-8 and prevents non-English scripts, including Cyrillic, from entering PAC dialogue. This is an encoding/script boundary, not an English-language understanding test. When the byte limit is reached, the runtime closes the message explicitly. These constraints do not guarantee semantic correctness.

## Subject sessions

The Python runtime shares model weights while maintaining an isolated recurrent state per subject:

    from pac_rill import RillSessionPool
    from pac_rill.generate import load_model_checkpoint
    import torch

    model = load_model_checkpoint(
        "checkpoints/pac-rill.pt",
        torch.device("cpu"),
    )
    subjects = RillSessionPool(model, max_subjects=5)
    reply = subjects.respond(
        "subject-1",
        "What do you see?",
        world_context="Visible: one oak tree, one stone block. No campfire is visible.",
    )

user_text and world_context must be ASCII. The session layer rejects non-ASCII content before inference. world_context must be assembled by the authoritative PAC controller from the subject's actual perception. It is not proof that the model understands or obeys the facts. The validation layer must still check every factual claim or action proposal. PAC-Rill does not execute Minecraft actions.

Persist subject state with subjects.state_dict() and restore it with subjects.load_state_dict(...). Store this state alongside the matching model version and subject identities. Recurrent state from a different model version/configuration must not be reused.

## ONNX export and verification

Install requirements-onnx.txt, train a checkpoint, and run:

    python -m pac_rill.export_onnx --checkpoint checkpoints/pac-rill.pt --out exports/pac-rill-step.onnx

The exported graph processes exactly one token per call. Inputs are token_ids (int64[batch]), fast, slow, event (float[batch,width]), and ring (float[batch,window,width]). Outputs are logits and the four updated state tensors.

The exporter runs ONNX graph validation, compares ONNX Runtime output against PyTorch, and checks a second batch size. The graph deliberately does not contain a Python-unrolled sequence loop. The host owns the byte-generation loop, ASCII output constraint, message-stop handling, and per-subject state.

## INT8 ONNX deployment

After exporting and verifying the FP32 graph, quantize its matrix weights:

    python -m pac_rill.quantize_onnx --source exports/pac-rill-step.onnx --out exports/pac-rill-step-int8.onnx

This uses ONNX Runtime dynamic per-channel INT8 weight quantization for MatMul/Gemm operators. It does not quantize recurrent state tensors or change the Python training checkpoint. Keep the FP32 graph as the reference and test response quality, latency, and actual file size on the target runtime before choosing the INT8 graph. Quantization can change outputs; it is not automatically better for every tiny model.

## Tests

    python -m unittest discover -s tests -v

Windows CI uses windows-2022 and installs ONNX Runtime so unit, training-resume, UTF-8, session-isolation, and ONNX-equivalence tests run together.

## Known limits

- No trained checkpoint or validated production corpus is included.
- A small parameter count does not establish language quality or a world record.
- UTF-8 validity and message framing do not guarantee truthful or grounded text.
- Recurrent state is not autobiographical memory; PAC must keep durable memories in its own memory subsystem.
- The Python subject-session pool is not a Forge integration. Java/Forge integration and persistence wiring still require implementation and in-game tests.
- The model does not demonstrate consciousness.

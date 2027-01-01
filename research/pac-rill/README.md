# PAC-Rill

Status: experimental from-scratch demo checkpoint trained on a reviewed 276-conversation English corpus. It is not a production conversational model.

PAC-Rill is PAC's compact speech renderer, not its cognitive core. PAC decides whether to speak, what the subject intends to communicate, what it has observed, what it remembers, and which actions are available. PAC-Rill only verbalizes a speech intent selected by the cognitive core.

No pretrained language weights, tokenizer vocabulary, distillation, external model, or fine-tuning are used. The model is initialized randomly and trained only from user-supplied text.

## Architecture

The internal codec uses raw UTF-8 bytes plus six control tokens:

| ID | Token | Purpose |
|---:|---|---|
| 256 | BOS | Begin a document or conversation |
| 257 | EOS | End a conversation |
| 258 | USER | Begin a user message |
| 259 | ASSISTANT | Begin an assistant message |
| 260 | SYSTEM | Begin trusted controller context or speech intent |
| 261 | END_MESSAGE | End one message |

PAC's live speech interface is stricter than the general codec: user-facing text, trusted world context, training text, and generated speech must be ASCII. The runtime cannot emit Cyrillic or other non-ASCII scripts. This is a script/encoding restriction, not a general English-language detector; corpus content still requires English review.

The model has a tied input/output byte embedding, a fast recurrent trace, a slow recurrent trace, an event trace, and a short recency ring. A learned predictor estimates the current byte embedding from the prior recurrent state. Its residual drives the event gate and receives a small auxiliary prediction loss.

The eight-slot ring stores only the eight most recent byte embeddings. It is a short byte-level recency buffer, not word memory, semantic memory, or autobiographical memory. The auxiliary prediction loss is computed only when the training path explicitly requests it; inference and ONNX execution do not pay that extra cost. The recurrent update operator is shared across a configurable number of microsteps. PACRillLM.step() processes one token and is the stable runtime/ONNX boundary. forward() is a PyTorch sequence convenience wrapper.

These are implementation choices, not a claim that every component is unprecedented in the research literature.

## Default footprint

Default configuration: width 48, memory window 8, and 2 shared microsteps.

- 35,942 trainable parameters.
- 143,768 bytes of FP32 parameter storage, excluding serialization/runtime overhead.
- 2,112 bytes of FP32 recurrent state per subject.
- Five subject states require 10,560 bytes of recurrent state.

INT8 deployment is provided separately through ONNX Runtime dynamic per-channel weight quantization. The quantized ONNX graph is verified as a runnable graph, but its response-quality and performance impact must be measured on the target runtime.

## Training data

No trained checkpoint or production corpus is bundled. The model must learn PAC's speech patterns from a reviewed corpus.

Use JSONL for conversations. Each physical line is one independent conversation with a messages array. Allowed roles are system, user, and assistant. Each content field is a string. Each conversation becomes its own training document.

For PAC data, include:
- grounded observations supplied by the cognitive core;
- the user message, when relevant;
- an explicit system message describing the authoritative speech intent;
- an assistant response that verbalizes only that intent;
- uncertainty and corrections when the core has not supplied a fact;
- varied short English dialogue, without invented blocks, items, locations, or actions.

Example structure:

    {"messages":[{"role":"system","content":"Authoritative current context: Visible: one oak tree."},{"role":"user","content":"What do you see?"},{"role":"system","content":"Authoritative speech intent: Tell the player you can see one oak tree."},{"role":"assistant","content":"I can see an oak tree."}]}

TXT files are also accepted. Blank-line-separated paragraphs become independent documents, but JSONL is preferred because it preserves the message protocol.

The trainer rejects non-ASCII content, removes exact duplicate documents, requires at least two independent documents, and splits whole conversations into train and validation sets. For JSONL dialogue, system and user messages are context only; language-model loss is applied to assistant reply bytes and assistant message boundaries. This prevents repeated prompt text from dominating the training objective. It does not automatically detect near-duplicates or determine whether Latin-script text is English. Manually review the corpus and keep near-duplicates out of both partitions.

Training data must be permission-cleared and must not contain private player data, secrets, or identifying information. The repository's examples are format demonstrations, not a production corpus.

## Install and train from random initialization

The Windows test workflow pins the exact dependency versions that passed CI: PyTorch 2.16.0, NumPy 2.4.6, ONNX 1.24.0, and ONNX Runtime 1.32.0.

From research/pac-rill:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements-onnx.txt
    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 5000

The steps value is the total optimizer-update target. Training carries recurrent state across contiguous chunks of the same document and detaches state at chunk boundaries (truncated backpropagation through time). State resets between documents.

The trainer writes:
- checkpoints/pac-rill.pt: best inference checkpoint selected by document-level validation cross-entropy.
- checkpoints/pac-rill.last.pt: resumable checkpoint with model weights, optimizer state, document cursor, recurrent state, RNG state, and data/split fingerprints.

Resume the same run with:

    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 10000 --resume checkpoints/pac-rill.last.pt

The requested steps value is the total target count, not the number of additional updates. Resume rejects changed data, split, model configuration, training settings, or device type. The paired best inference checkpoint must remain available. Checkpoints are written atomically at evaluation intervals.

## Generate a response

    python -m pac_rill.generate --checkpoint checkpoints/pac-rill.pt --prompt "Hello."

This CLI is a model smoke-test interface. In PAC, the preferred API is RillSessionPool.render(), not free-form autonomous answering.

Generation accepts at most 2,048 input tokens and at most 512 output bytes per reply. It stops at END_MESSAGE or EOS, restricts output to printable ASCII plus tab/newline/carriage return, and forces a message boundary at the byte limit. It rejects an empty generated message. These constraints do not guarantee semantic correctness.

## PAC speech sessions

Load one model and create five independent subject states:

    import torch
    from pac_rill import RillSessionPool
    from pac_rill.generate import load_model_checkpoint

    model = load_model_checkpoint("checkpoints/pac-rill.pt", torch.device("cpu"))
    subjects = RillSessionPool(model, max_subjects=5)

    reply = subjects.render(
        "subject-1",
        speech_intent="Tell the player I am near the river and ask if they need help.",
        user_text="Where are you?",
        world_context="Visible: one river. Known: the player asked for my location.",
    )

PAC's cognitive core must decide whether to call render at all. Not speaking is a decision made by PAC, not a random empty response from the language model. The speech intent is authoritative: it describes what the subject has already decided to communicate. The model must not be asked to choose goals, actions, relationships, or facts.

The world context must be assembled by the authoritative PAC controller from the subject's actual visibility-limited perception and authorized memory. It is supplied as context, not treated as proof. A server-side validator must still check claims and all actions. PAC-Rill never executes Minecraft actions.

Each subject has separate recurrent state, turn count, and deterministic seed while sharing immutable model weights. Persist state with subjects.state_dict() and restore with subjects.load_state_dict(...). Session snapshots are bound to the exact model fingerprint and generation settings.

## Talk to the demo checkpoint

After downloading and extracting the training artifact, open a terminal in the extracted folder containing README.md, pac_rill/, and checkpoints/:

    python -m venv .venv
    .venv\\Scripts\\Activate.ps1
    python -m pip install -r requirements.txt
    python -m pac_rill.chat --checkpoint checkpoints/pac-rill-chat-demo.pt

On Windows, double-click run-chat.bat. It creates a Python 3.11 virtual environment, installs the pinned runtime dependency, and starts the chat. Type English messages. The conversation state persists during that process. Use /reset to start a new conversation and /quit to exit. This free-chat harness is for testing the trained speech model; it does not replace the PAC cognitive core or its speech-intent interface. The model is small and experimental, so replies may be repetitive or inaccurate.

## Talk to PAC-Rill

The from-scratch byte model in this research branch is an architecture experiment. It has a trained checkpoint, but its generated language is not reliable enough for conversation. Use the SmolLM2 speech backend for the interactive chat.

On Windows, double-click `run-chat-smollm2.bat`. The first launch creates a separate Python 3.11 environment, installs `requirements-chat.txt`, and downloads `HuggingFaceTB/SmolLM2-135M-Instruct` from Hugging Face. An internet connection is required for the first model download. Later launches use the local model cache.

You can also pass command-line options through the batch file, for example:

    run-chat-smollm2.bat --device cpu
    run-chat-smollm2.bat --temperature 0.4
    run-chat-smollm2.bat --model C:\\Models\\SmolLM2-135M-Instruct

Type English messages. Use `/reset` to clear the current conversation and `/quit` to exit. The chat history stays in memory only while the program is running. The speech model does not observe Minecraft or select actions; the PAC cognitive core remains authoritative for perception, memory, planning, and actions.

## ONNX export and verification

Export and numerically compare the single-token graph with PyTorch:

    python -m pac_rill.export_onnx --checkpoint checkpoints/pac-rill.pt --out exports/pac-rill-step.onnx

The graph processes one token per call. Inputs are token_ids (int64[batch]), fast, slow, event (float[batch,width]), and ring (float[batch,window,width]). Outputs are logits and four updated state tensors. The exporter checks graph validity, PyTorch/ONNX output equivalence, and a second batch size.

Quantize matrix weights for a smaller deployment graph:

    python -m pac_rill.quantize_onnx --source exports/pac-rill-step.onnx --out exports/pac-rill-step-int8.onnx

Keep FP32 as the reference. Quantization can change output quality and must be benchmarked on the target runtime.

## Tests

    python -m unittest discover -s tests -v

Windows CI uses windows-2022 and runs model, UTF-8/ASCII, corpus, resume, subject isolation, ONNX export, and quantization tests.

## Known limits

- The bundled demo checkpoint is experimental and trained on a small authored corpus; it is not a production checkpoint.
- Parameter count does not establish language quality or a world record.
- ASCII output does not guarantee English grammar or truthful statements.
- Recurrent state is not autobiographical memory; durable memories belong to PAC's own memory subsystem.
- The Python subject-session pool is not a Forge integration. Java/Forge ONNX packaging, game-save persistence, scheduling, and in-game behaviour tests remain separate implementation work.
- The model does not demonstrate consciousness.

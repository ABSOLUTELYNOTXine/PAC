# PAC-Rill

Status: NOT APPROVED for conversational testing. The current raw byte model produces incoherent free-form replies. The current cognitive demonstration is a hand-authored rule/state tracker and response planner, not a learned conversational model or evidence of consciousness. A new artifact is published only after the raw-model approval gate passes.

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

The compact baseline uses an eight-slot ring. The dialogue-training model uses a 256-slot ring with learned content attention: a query is matched directly against retained byte embeddings, with an age bias, so the current state can retrieve relevant recent byte embeddings by content. This is a bounded working-memory mechanism, not durable autobiographical memory. The auxiliary prediction loss is computed only when the training path explicitly requests it; inference and ONNX execution do not pay that extra cost. The recurrent update operator is shared across a configurable number of microsteps. PACRillLM.step() processes one token and is the stable runtime/ONNX boundary. forward() is a PyTorch sequence convenience wrapper.

These are implementation choices, not a claim that every component is unprecedented in the research literature.

## Default footprint

Compact baseline configuration: width 48, memory window 8, and 2 shared microsteps. The dialogue-training workflow uses a width-64 model, a 256-slot content-addressable window, and one shared microstep.

- 38,246 trainable parameters.
- 152,984 bytes of FP32 parameter storage, excluding serialization/runtime overhead.
- 2,112 bytes of FP32 recurrent state per subject.
- Five baseline subject states require 10,560 bytes of recurrent state.

INT8 deployment is provided separately through ONNX Runtime dynamic per-channel weight quantization. The quantized ONNX graph is verified as a runnable graph, but its response-quality and performance impact must be measured on the target runtime.

## Training data

No trained checkpoint or production corpus is bundled. The model must learn PAC's speech patterns from a reviewed corpus.

Use JSONL for conversations. Each physical line is one independent conversation with a messages array. Allowed roles are system, user, and assistant. Each content field is a string. Each conversation becomes its own training document. The corpus includes 276 original conversations and 65 additional multi-turn dialogues covering names, references, preferences, corrections, topic returns, uncertainty, and grounded observations.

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
    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 3000 --sequence-length 512 --learning-rate 0.0008 --width 64 --window 256 --microsteps 1

The steps value is the total optimizer-update target. Training carries recurrent state across contiguous chunks of the same document and detaches state at chunk boundaries (truncated backpropagation through time). State resets between documents.

The trainer writes:
- checkpoints/pac-rill.pt: best inference checkpoint selected by document-level validation cross-entropy.
- checkpoints/pac-rill.last.pt: resumable checkpoint with model weights, optimizer state, document cursor, recurrent state, RNG state, and data/split fingerprints.

Resume the same run with:

    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 6000 --sequence-length 512 --learning-rate 0.0008 --seed 41 --width 64 --window 256 --microsteps 1 --resume checkpoints/pac-rill.last.pt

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

## Run PAC-Rill's from-scratch chat

This branch uses only the PAC-Rill model implemented in this repository. PAC-Rill is initialized randomly and trained from the reviewed project corpus. No pretrained language model, third-party model weights, external tokenizer, or hosted inference service is used.

The model is experimental. Its current language quality is limited and it may produce repetitive, awkward, or incorrect replies. Do not treat the free-chat harness as a finished conversational agent. This limitation is not a reason to substitute another model.

### Run on Windows

Do not use an older `pac-rill-chat-demo` artifact for approval. Earlier artifacts used a rule-driven cognitive demonstration for the approval transcript and did not validate raw neural dialogue. Wait for a new artifact only after the raw-model approval workflow passes.

The launcher creates a Python 3.11 virtual environment, installs the pinned PyTorch runtime, and loads `checkpoints/pac-rill-chat-demo.pt`. It does not download model weights. An internet connection is needed only when pip must install the runtime dependency. The current raw model has 62,414 parameters and was trained for 3,000 updates on 341 conversations. That scale has not produced usable general dialogue. The training workflow now tests raw generation directly and will not upload an approval artifact when continuity or required facts fail.

Type English messages. Use `/reset` to clear the current transcript and `/quit` to exit. Each reply is conditioned on the retained transcript, not only on the recurrent state. The current chat keeps the complete dialogue within a 512-token context budget and removes only the oldest completed user/assistant turns when that limit is reached. The transcript remains in memory only while the process is running.

### Train locally instead

From `research/pac-rill`:

    py -3.11 -m venv .venv
    .venv\\Scripts\\activate
    python -m pip install -r requirements.txt
    python -m pac_rill.train --data data --out checkpoints/pac-rill-chat-demo.pt --steps 3000 --sequence-length 512 --learning-rate 0.0008 --eval-every 250 --seed 41 --width 64 --window 256 --microsteps 1
    run-chat.bat

The chat harness uses the trained checkpoint directly. The model has no direct access to Minecraft; the PAC cognitive core must supply verified observations, memory, and speech intent. The model does not select or execute game actions.

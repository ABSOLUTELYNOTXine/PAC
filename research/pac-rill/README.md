# PAC-Rill

Status: original research prototype; untrained until a corpus is supplied.

PAC-Rill is a compact byte-level language model written for PAC's speech layer. It is not the cognitive core. Memory, attention, affect, planning, world modelling, and action selection remain outside the language model.

## Design

No pretrained weights, pretrained tokenizer, model distillation, or fine-tuning of an existing network are used. Text is represented as raw UTF-8 bytes plus one document-start symbol.

The model combines four implementation choices:

1. One tied 257-by-width matrix embeds input bytes and scores output bytes.
2. A prediction residual estimates input surprise; that signal controls writing into a separate event trace.
3. Fast and slow recurrent traces retain different time scales and can be carried between calls.
4. The same update operator is reused for multiple microsteps per byte, adding computation without duplicating layer weights.

A short recency memory uses the most recent byte embeddings. Persistent autobiographical memory belongs to PAC, not this speech model.

These are the design choices of this implementation, not a claim that every component is unprecedented in the research literature. Its purpose is to make the architecture, initialization, size, and training measurable.

## Default footprint

The default configuration is width 48, an 8-byte local memory, and 2 shared microsteps. It contains 35,696 trainable parameters. That is 142,784 bytes of FP32 parameter storage before serialization overhead, optimizer state, activations, and runtime memory. The parameter count is printed by the trainer and covered by a test.

This model is intentionally narrow. It is not expected to behave like a general-purpose conversational model without a substantial, carefully curated training corpus. A low byte-level validation loss does not prove groundedness, context retention, or safe refusal.

## Train from random initialization

Install PyTorch, place UTF-8 text files in data/, then run:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m pac_rill.train --data data --out checkpoints/pac-rill.pt --steps 5000

The trainer reserves the final 5% of the concatenated corpus for validation. It saves the best checkpoint to the requested path and the latest checkpoint to a .last.pt sibling. Every run starts from random initialization.

For PAC, the corpus should contain short grounded English exchanges, uncertainty when information is missing, examples of refusing unsupported assumptions, and language tied to observed game state. Do not put private player data into training files.

## Generate

    python -m pac_rill.generate --checkpoint checkpoints/pac-rill.pt --prompt "USER: Hello.\nPAC:"

## ONNX export

Install the optional ONNX package, then run:

    pip install onnx
    python -m pac_rill.export_onnx --checkpoint checkpoints/pac-rill.pt --out exports/pac-rill.onnx

The ONNX interface takes input_ids, fast, slow, event, and ring. It returns logits and the four updated state tensors. A runtime must preserve these states separately for every PAC subject.

## Tests

    python -m unittest discover -s tests -v

## Boundaries

- This is not demonstrated to be the world's smallest language model.
- It is not yet trained, instruction-tuned, or integrated into the Forge mod.
- It does not guarantee truthfulness or prevent hallucinations by itself.
- It does not demonstrate consciousness.

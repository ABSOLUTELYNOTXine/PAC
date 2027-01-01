PAC-RILL CHAT
==============

What this is
------------
A small experimental English text chat powered only by PAC-Rill, the model implemented in this repository.

PAC-Rill is initialized randomly and trained from the project's reviewed conversation corpus. No pretrained language model, third-party model weights, external tokenizer, or hosted inference service is used.

The current model is experimental. Its replies may be repetitive, awkward, or incorrect. This is the actual output of the project's own model, not a finished conversational system.

Start on Windows
----------------
1. Download and extract the pac-rill-chat-demo GitHub Actions artifact. It contains this package and the trained PAC-Rill checkpoint.
2. Install 64-bit Python 3.11 and make sure the Python Launcher (py.exe) is available.
3. Double-click run-chat.bat.
4. The launcher creates a local .venv, installs the pinned PyTorch runtime, and loads checkpoints\pac-rill-chat-demo.pt.

The launcher does not download model weights. An internet connection is needed only if pip must install PyTorch.

Conversation
------------
Type in English and press Enter.
- /reset clears the retained conversation transcript.
- /quit closes the chat.

The full transcript is retained in memory up to a 512-token context budget. When the limit is reached, the oldest completed user/assistant turns are removed as whole pairs. PAC-Rill's own recurrent core uses a 256-slot content-addressable working-memory ring with learned query/key/value attention over recent byte embeddings. The transcript is not saved after exit.

Model and project boundaries
----------------------------
Model: PAC-Rill, initialized from random weights and trained from the PAC-Rill source and corpus in this repository.

The model is not connected to a running Minecraft instance. It receives no live game observations and cannot inspect blocks, entities, inventory, position, sounds, or player actions.

The model does not choose or execute actions. In the intended PAC architecture, perception, memory, internal state, planning, and action selection remain in the PAC cognitive core. PAC-Rill only generates text from the supplied prompt/context.

English-only input/output is enforced by the byte-level runtime policy. The chat replays the retained transcript on every turn so follow-up questions can refer to earlier messages. This helps preserve context but does not guarantee perfect recall, grammar, or factual accuracy. The artifact includes reports/dialogue-context.json and reports/approval-transcript.txt for review.

Options
-------
The batch file accepts the PAC-Rill chat command-line arguments:
  run-chat.bat --device cpu
  run-chat.bat --temperature 0.4
  run-chat.bat --seed 41
  run-chat.bat --max-new-bytes 160
  run-chat.bat --top-k 16

Default device selection is automatic. Use --device cpu to force CPU execution, or --device cuda when your PyTorch installation supports CUDA.

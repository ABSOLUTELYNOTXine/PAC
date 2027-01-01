PAC-RILL CHAT
==============

What this is
------------
A small, standalone English text chat using HuggingFaceTB/SmolLM2-135M-Instruct as the speech model for the PAC project.

The from-scratch 35,942-parameter byte model is kept as a research experiment. Its generated language did not pass the conversation-quality checks, so it is not used by this chat launcher.

Start on Windows
----------------
1. Extract all files in this folder.
2. Install 64-bit Python 3.11 and make sure the Python Launcher (py.exe) is available.
3. Double-click run-chat-smollm2.bat.
4. On first launch, the script creates .venv-smollm2, installs the pinned Python packages, and downloads the model.

An internet connection is needed on first launch. The model is cached locally for later runs. The first startup may take longer because the model weights need to download.

Conversation
------------
Type in English and press Enter.
- /reset clears the current conversation.
- /quit closes the chat.

Conversation history remains in memory only while this program is running. It is not saved after exit.

Model and project boundaries
----------------------------
Model: HuggingFaceTB/SmolLM2-135M-Instruct
Model licence: Apache-2.0
Model page: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct

This is a pretrained speech model wrapped with a PAC-specific prompt and dialogue examples. The 276-example PAC dialogue corpus was used for the separate from-scratch research model; it was not used to fine-tune SmolLM2.

This standalone chat is not connected to a running Minecraft instance. It receives no live game observations and cannot inspect blocks, entities, inventory, position, sounds, or player actions. The launcher includes a deterministic guard so direct questions about unavailable world observations do not get invented answers.

The model does not choose or execute actions. In the intended PAC architecture, perception, memory, internal state, planning, and action selection remain in the PAC cognitive core. The language model only renders supplied intent as text.

English-only input/output is enforced by the chat wrapper. The model can still produce inaccurate or awkward language in ordinary conversation; check important claims rather than treating it as an authority.

Options
-------
The batch file accepts normal command-line arguments:
  run-chat-smollm2.bat --device cpu
  run-chat-smollm2.bat --temperature 0.4
  run-chat-smollm2.bat --model C:\Models\SmolLM2-135M-Instruct

Default device selection is automatic. Use --device cpu to force CPU execution, or --device cuda when your PyTorch installation supports CUDA.

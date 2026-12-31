# Manual SmolLM2 candidate test

The dedicated **PAC SmolLM2 Open Intentions Candidate Training** workflow trains
only the compact dialogue model from the expanded 573-example PAC corpus. It does
not retrain PACBrain, export INT4 weights or build the Forge JAR. After fine-tuning,
it uploads the merged candidate as `pac-smollm2-135m-manual-test`.

The workflow prints held-out diagnostics but has no automatic quality gate:
you decide whether the candidate's conversation quality is acceptable.

## Download and extract

1. Open the **PAC SmolLM2 Open Intentions Candidate Training** run in GitHub Actions.
2. Download the artifact named `pac-smollm2-135m-manual-test`.
3. Extract it into `native-model/artifacts/smollm2-135m-pac-finetuned/`.
   The model folder must contain `config.json`, tokenizer files and
   `model.safetensors` (or its sharded equivalents).

## Install and start the chat on Windows

From the repository's `native-model` directory:

```powershell
py -3.11 -m venv .venv-chat
.\.venv-chat\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch transformers==4.49.0 peft==0.14.0 accelerate==1.2.1 safetensors
$env:PYTHONPATH = "src"
python scripts/test_smollm2_chat.py --model-dir artifacts/smollm2-135m-pac-finetuned --device auto
```

The script uses CUDA when the installed PyTorch build supports it, otherwise CPU.
Type in English to match the model's training language. Use `/reset` to clear
the conversation and `/quit` to exit.

Each response displays the natural-language reply and the model's intention.
The currently implemented actions (`NONE`, `FOLLOW_SPEAKER`, `STOP` and
`COLLECT_VISIBLE_ITEM`) are displayed as ACTION. Any other short, free-form
intention description is displayed as an INTENT PROPOSAL and is not executed
by this console harness. In the Forge runtime, unimplemented intentions are
preserved in the subject's reflection memory rather than silently converted to NONE.
The intention field accepts concise natural-language text up to 256 characters;
it does not require a predefined action name.

This is a direct model conversation harness, not a claim that the model has
autonomous memory or live Minecraft perception. The test chat retains only the
last eight user/NPC turns and supplies a fixed, explicitly limited camp context.
A deliberate [SILENCE] is a valid model response; malformed JSON is reported
separately as INVALID OUTPUT.

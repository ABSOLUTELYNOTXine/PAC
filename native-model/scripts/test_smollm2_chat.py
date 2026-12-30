from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Run from native-model with PYTHONPATH=src so this uses the same prompt contract
# as training and the in-game runtime.
from pac_rpcm.smollm_finetune import (
    GENERATION_REPETITION_PENALTY,
    GENERATION_TEMPERATURE,
    GENERATION_TOP_K,
    GENERATION_TOP_P,
    MAX_NEW_TOKENS,
    EXECUTABLE_ACTIONS,
    normalize_action_label,
    PERSONA,
    is_valid_payload_schema,
    parse_structured_output,
    training_prompt,
)

SUBJECT = "Ash"
RECENT_TURNS = 8


def build_prompt(message: str, history: list[tuple[str, str]]) -> str:
    recent = (
        "\n".join(f"{speaker}: {text}" for speaker, text in history[-RECENT_TURNS:])
        if history
        else "no recent conversation"
    )
    prompt = "\n".join(
        (
            "[PAC_DIALOGUE_V1]",
            f"SUBJECT={SUBJECT}",
            "LANGUAGE=English",
            "STYLE=Speak like a real person in a small tribe, not a helpful assistant. "
            "Use ordinary spoken words, contractions, varied short turns, direct opinions, "
            "uncertainty, humour and natural disagreement. Do not lecture, narrate or offer generic help.",
            "ACTIVITY=spending time near the tribe's camp",
            "DESTINATION=No specific destination is known.",
            "PLAN=The tribe is going about its daily work and discussing what to do next.",
            "INVENTORY=The exact carried supplies are not fully known.",
            "VISIBLE_COLLECTIBLE_ITEM=none",
            "RELATIONSHIP=The listener is not yet fully known. Trust should depend on remembered interactions.",
            "MEMORY=No shared personal memories have been established yet in this test conversation.",
            "BELIEFS=Use direct observations as stronger evidence than second-hand reports. Unknown facts remain unknown.",
            "QUESTIONS=What is worth discussing or doing next?",
            f"RECENT_CONVERSATION={recent}",
            f"MESSAGE={message.strip()}",
            "TASK=reply-json",
            "OUTPUT=",
        )
    )
    return training_prompt(prompt)


def load_candidate(model_dir: Path, requested_device: str):
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Model folder not found: {model_dir}\n"
            "Extract the pac-smollm2-135m-manual-test artifact and point --model-dir "
            "at the folder containing config.json and model.safetensors."
        )
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"{model_dir} does not contain config.json")

    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested_device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation has no CUDA support.")

    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.inference_mode()
def generate_reply(model, tokenizer, device: str, prompt: str) -> tuple[dict | None, str]:
    messages = [
        {"role": "system", "content": PERSONA},
        {"role": "user", "content": prompt},
    ]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    encoded = encoded.to(device)
    attention_mask = torch.ones_like(encoded)
    generated = model.generate(
        input_ids=encoded,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=GENERATION_TEMPERATURE,
        top_p=GENERATION_TOP_P,
        top_k=GENERATION_TOP_K,
        repetition_penalty=GENERATION_REPETITION_PENALTY,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    raw = tokenizer.decode(
        generated[0, encoded.shape[1]:].tolist(),
        skip_special_tokens=True,
    ).strip()
    payload = parse_structured_output(raw)
    if not is_valid_payload_schema(payload):
        return None, raw
    return payload, raw


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Talk directly to the PAC fine-tuned SmolLM2 candidate."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/smollm2-135m-pac-finetuned"),
        help="Extracted model directory containing config.json and safetensors weights.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Use CUDA when available, otherwise CPU.",
    )
    args = parser.parse_args()

    try:
        model, tokenizer, device = load_candidate(args.model_dir, args.device)
    except Exception as error:
        print(f"Could not load the PAC candidate: {error}", file=sys.stderr)
        return 2

    print(f"Loaded PAC SmolLM2 candidate on {device}.")
    print("Type in English. Commands: /reset clears the conversation, /quit exits.")
    history: list[tuple[str, str]] = []

    while True:
        try:
            user_message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nConversation ended.")
            break
        if not user_message:
            continue
        if user_message.casefold() in {"/quit", "/exit"}:
            break
        if user_message.casefold() == "/reset":
            history.clear()
            print("Conversation history cleared.")
            continue

        prompt = build_prompt(user_message, history)
        try:
            payload, raw = generate_reply(model, tokenizer, device, prompt)
        except Exception as error:
            print(f"Generation failed: {error}", file=sys.stderr)
            continue

        if payload is None:
            print(f"Ash [INVALID OUTPUT]: {raw or '(empty response)'}")
            history.append(("Player", user_message))
            history.append((SUBJECT, "[previous turn produced no valid structured response]"))
            continue

        action = normalize_action_label(payload["action"])
        reply = payload["reply"]
        if action in EXECUTABLE_ACTIONS:
            action_display = f"[ACTION={action}]"
        else:
            action_display = f"[INTENT PROPOSAL={action}; NOT EXECUTED]"
        if reply.casefold() == "[silence]":
            print(f"Ash {action_display}: [SILENCE]")
        else:
            print(f"Ash {action_display}: {reply}")
        if payload["report_person"]:
            print(
                f"Report: {payload['report_person']} "
                f"({payload['report_sentiment']})"
            )
        history.append(("Player", user_message))
        history.append((SUBJECT, reply))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

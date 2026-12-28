from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_SEQUENCE_LENGTH = 1536
MAX_NEW_TOKENS = 128
PERSONA = """You are a real individual member of a small prehistoric tribe.
Speak like a person talking to another person, not like an AI assistant,
customer-support agent, narrator or lecturer. Use ordinary spoken English,
contractions, natural pauses, short varied sentences, direct opinions,
humour, mild teasing, uncertainty and disagreement when appropriate.
You have your own memories and relationships. Do not say generic phrases
such as 'I can help with that' or 'How may I assist you?'. Do not repeat
the player's words as a greeting. Talk about practical life, camp plans,
resources, food, water, shelter, scouting, group work and shared experiences.
Never invent observations. Treat a player's claim as a report, not proof.
Return only the structured reply requested by the user context."""


def load_examples(path: Path) -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    allowed_actions = {"NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM"}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt, completion = row.get("prompt"), row.get("completion")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"missing prompt at corpus line {line_number}")
        payload = json.loads(completion)
        if not isinstance(payload, dict) or not isinstance(payload.get("reply"), str):
            raise ValueError(f"invalid reply target at corpus line {line_number}")
        if not payload["reply"].strip() or payload.get("action") not in allowed_actions:
            raise ValueError(f"invalid reply/action at corpus line {line_number}")
        if not isinstance(payload.get("report_person"), str):
            raise ValueError(f"report_person must be text at corpus line {line_number}")
        if payload.get("report_sentiment") not in {"neutral", "negative"}:
            raise ValueError(f"invalid report_sentiment at corpus line {line_number}")
        if payload["report_sentiment"] == "negative" and not payload["report_person"].strip():
            raise ValueError(f"negative reports must name a person at corpus line {line_number}")
        examples.append((prompt.strip(), json.dumps(payload, ensure_ascii=False)))
    if len(examples) < 40:
        raise ValueError("PAC SmolLM2 fine-tuning requires at least 40 valid original examples")
    return examples


def split_examples(
    examples: list[tuple[str, str]], validation_fraction: float, seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    validation_count = max(1, int(round(len(order) * validation_fraction)))
    validation_set = set(order[:validation_count])
    train = [row for index, row in enumerate(examples) if index not in validation_set]
    validation = [row for index, row in enumerate(examples) if index in validation_set]
    return train, validation


def encode_dialogue(
    tokenizer,
    prompt: str,
    completion: str,
    maximum_length: int,
) -> tuple[list[int], list[int]]:
    messages = [
        {"role": "system", "content": PERSONA},
        {"role": "user", "content": prompt},
    ]
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    full_ids = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": completion}],
        tokenize=True,
        add_generation_prompt=False,
    )
    if not isinstance(prompt_ids, list) or not isinstance(full_ids, list):
        raise TypeError("SmolLM2 tokenizer chat template must return token ID lists")
    if len(full_ids) <= len(prompt_ids) or full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("SmolLM2 chat template produced an incompatible prompt/completion prefix")

    reply_ids = full_ids[len(prompt_ids):]
    if len(reply_ids) >= maximum_length - 32:
        raise ValueError("a PAC dialogue completion exceeds the supported sequence window")
    max_prompt = maximum_length - len(reply_ids)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    input_ids = prompt_ids + reply_ids
    labels = ([-100] * len(prompt_ids)) + reply_ids
    if not any(value != -100 for value in labels):
        raise ValueError("PAC fine-tune example has no supervised reply tokens")
    return input_ids, labels


def evaluate_generation(model, tokenizer, examples, device, limit=24) -> dict[str, object]:
    model.eval()
    selected = examples[: min(limit, len(examples))]
    valid_json = 0
    nonempty_reply = 0
    valid_action = 0
    replies: list[str] = []
    assistant_style_replies = 0
    samples: list[dict[str, str]] = []
    for prompt, expected in selected:
        messages = [
            {"role": "system", "content": PERSONA},
            {"role": "user", "content": prompt},
        ]
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        attention = torch.ones_like(input_tensor)
        with torch.no_grad():
            generated = model.generate(
                input_ids=input_tensor,
                attention_mask=attention,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(
            generated[0, len(input_ids):].tolist(),
            skip_special_tokens=True,
        ).strip()
        try:
            first, last = text.find("{"), text.rfind("}")
            if first < 0 or last <= first:
                raise ValueError("no JSON object")
            payload = json.loads(text[first:last + 1])
        except (json.JSONDecodeError, ValueError):
            if len(samples) < 12:
                samples.append({
                    "message": prompt.split("MESSAGE=", 1)[-1][:140],
                    "expected": expected[:180],
                    "generated": text[:200],
                    "valid_json": "false",
                })
            continue

        valid_json += 1
        reply = payload.get("reply")
        if isinstance(reply, str) and reply.strip():
            clean_reply = reply.strip()
            nonempty_reply += 1
            replies.append(clean_reply.casefold())
            lowered = clean_reply.casefold()
            if any(phrase in lowered for phrase in (
                "as an ai", "as a language model", "how can i assist",
                "how may i help", "i can help you with that", "certainly, i can help",
            )):
                assistant_style_replies += 1
        if payload.get("action") in {"NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM"}:
            valid_action += 1
        if len(samples) < 12:
            samples.append({
                "message": prompt.split("MESSAGE=", 1)[-1][:140],
                "expected": expected[:180],
                "generated": str(reply or "")[:200],
                "valid_json": "true",
            })

    denominator = float(len(selected)) if selected else 1.0
    return {
        "examples": len(selected),
        "valid_json_rate": valid_json / denominator,
        "nonempty_reply_rate": nonempty_reply / denominator,
        "valid_action_rate": valid_action / denominator,
        "unique_reply_rate": len(set(replies)) / max(1, len(replies)),
        "assistant_style_reply_rate": assistant_style_replies / max(1, len(replies)),
        "samples": samples,
    }


def train(
    dataset: Path,
    output: Path,
    *,
    base_model: str = BASE_MODEL,
    epochs: int = 3,
    learning_rate: float = 8.0e-5,
    max_sequence_length: int = MAX_SEQUENCE_LENGTH,
    gradient_accumulation: int = 8,
    seed: int = 73,
) -> dict[str, object]:
    if epochs < 1 or learning_rate <= 0 or gradient_accumulation < 1:
        raise ValueError("epochs, learning rate and gradient accumulation must be positive")
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    train_examples, validation_examples = split_examples(load_examples(dataset), 0.15, seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to("cpu")
    model.config.use_cache = False
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.train()

    encoded_train = [
        encode_dialogue(tokenizer, prompt, completion, max_sequence_length)
        for prompt, completion in train_examples
    ]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    accumulation = gradient_accumulation
    history: list[dict[str, float]] = []
    total_steps = 0
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(encoded_train)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        optimizer_steps = 0
        for index, (input_values, label_values) in enumerate(encoded_train):
            input_ids = torch.tensor([input_values], dtype=torch.long)
            labels = torch.tensor([label_values], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            output_values = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            loss = output_values.loss
            if not torch.isfinite(loss):
                raise RuntimeError("PAC SmolLM2 fine-tuning produced a non-finite loss")
            (loss / accumulation).backward()
            running_loss += float(loss.detach())
            final_batch = index == len(encoded_train) - 1
            if (index + 1) % accumulation == 0 or final_batch:
                clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            total_steps += 1

        history.append({
            "epoch": float(epoch + 1),
            "mean_reply_loss": running_loss / max(1, len(encoded_train)),
            "optimizer_steps": float(optimizer_steps),
        })
        model.eval()
        validation_metrics = evaluate_generation(
            model, tokenizer, validation_examples, torch.device("cpu")
        )
        history[-1]["valid_json_rate"] = float(validation_metrics["valid_json_rate"])
        history[-1]["nonempty_reply_rate"] = float(validation_metrics["nonempty_reply_rate"])
        model.train()

    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="1GB")
    tokenizer.save_pretrained(output)
    validation_metrics = evaluate_generation(
        merged, tokenizer, validation_examples, torch.device("cpu")
    )
    report = {
        "base_model": base_model,
        "fine_tuning": "LoRA r=8 alpha=16, merged into local model weights",
        "pretrained_base_used": True,
        "PAC_examples": len(train_examples) + len(validation_examples),
        "training_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "epochs": epochs,
        "max_sequence_length": max_sequence_length,
        "training_history": history,
        "held_out_generation": validation_metrics,
        "weights": "SmolLM2 base weights plus PAC LoRA updates, merged for ONNX export",
    }
    (output / "pac-finetune-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune compact SmolLM2 for PAC tribe dialogue")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/language/seed_dialogues.jsonl"))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--output", type=Path, default=Path("artifacts/smollm2-135m-pac-finetuned"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=8.0e-5)
    parser.add_argument("--max-sequence-length", type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args(argv)
    report = train(
        args.dataset, args.output, base_model=args.base_model, epochs=args.epochs,
        learning_rate=args.learning_rate, max_sequence_length=args.max_sequence_length,
        gradient_accumulation=args.gradient_accumulation, seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

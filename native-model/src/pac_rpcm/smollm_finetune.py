from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Iterable

import torch
from torch.nn import functional as F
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



ALLOWED_ACTIONS = frozenset({
    "NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM",
})

OUTPUT_CONTRACT = """TASK=reply-json
OUTPUT=Return exactly one JSON object with exactly these four string keys:
{"reply":"one or two short natural spoken sentences","action":"NONE","report_person":"","report_sentiment":"neutral"}
The action value must be exactly NONE, FOLLOW_SPEAKER, STOP or COLLECT_VISIBLE_ITEM.
Use NONE unless the message gives an explicit reason for an action and the target is visible in the supplied context. Never invent another action label.
For proactive messages that begin with "Speak to", reply with exactly [SILENCE] when there is no useful information grounded in personal memory or current perception. For incoming messages, answer naturally instead of using [SILENCE].
Use COLLECT_VISIBLE_ITEM only when VISIBLE_COLLECTIBLE_ITEM names an available visible item; otherwise use NONE.
Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
Use report_sentiment=negative only for a grounded warning about that named person. Otherwise use report_sentiment=neutral and an empty report_person.
Do not add Markdown, commentary, explanations or any text before or after the JSON object."""


def training_prompt(prompt: str) -> str:
    """Make training and held-out prompts carry the same output contract as the game runtime."""
    prefix = prompt.strip()
    if "VISIBLE_COLLECTIBLE_ITEM=" not in prefix:
        visible_item_line = "VISIBLE_COLLECTIBLE_ITEM=not reported in this example"
        if "\nTASK=reply-json" in prefix:
            prefix = prefix.replace("\nTASK=reply-json", f"\n{visible_item_line}\nTASK=reply-json", 1)
        else:
            prefix += f"\n{visible_item_line}"
    if "TASK=reply-json" in prefix:
        prefix = prefix.split("TASK=reply-json", 1)[0].rstrip()
    return f"{prefix}\n{OUTPUT_CONTRACT}"


def parse_structured_output(text: str) -> dict[str, object] | None:
    first = text.find("{")
    last = text.rfind("}")
    if first < 0 or last <= first:
        return None
    try:
        payload = json.loads(text[first:last + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def is_valid_payload_schema(payload: dict[str, object]) -> bool:
    required = {"reply", "action", "report_person", "report_sentiment"}
    if set(payload) != required:
        return False
    reply = payload.get("reply")
    action = payload.get("action")
    person = payload.get("report_person")
    sentiment = payload.get("report_sentiment")
    if not isinstance(reply, str) or not reply.strip():
        return False
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        return False
    if not isinstance(person, str) or not isinstance(sentiment, str) or sentiment not in {"neutral", "negative"}:
        return False
    if sentiment == "negative" and not person.strip():
        return False
    if sentiment == "neutral" and person.strip():
        return False
    return True


def _message_from_prompt(prompt: str) -> str:
    if "MESSAGE=" not in prompt:
        return ""
    return prompt.split("MESSAGE=", 1)[1].split("\nTASK=", 1)[0].strip()


def _normalise_for_echo(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def load_examples(path: Path) -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    seen_prompts: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"dialogue row must be an object at corpus line {line_number}")
        prompt, completion = row.get("prompt"), row.get("completion")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"missing prompt at corpus line {line_number}")
        if "[PAC_DIALOGUE_V1]" not in prompt or not _message_from_prompt(prompt):
            raise ValueError(f"invalid PAC dialogue prompt at corpus line {line_number}")
        prompt_key = prompt.strip()
        if prompt_key in seen_prompts:
            raise ValueError(f"duplicate dialogue prompt at corpus line {line_number}")
        seen_prompts.add(prompt_key)

        if not isinstance(completion, str) or not completion.strip():
            raise ValueError(f"missing completion at corpus line {line_number}")
        payload = json.loads(completion)
        if not isinstance(payload, dict) or not is_valid_payload_schema(payload):
            raise ValueError(f"invalid structured reply target at corpus line {line_number}")
        examples.append((training_prompt(prompt), json.dumps(payload, ensure_ascii=False)))
    if len(examples) < 40:
        raise ValueError("PAC SmolLM2 fine-tuning requires at least 40 valid original examples")
    return examples


def split_examples(
    examples: list[tuple[str, str]], validation_fraction: float, seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if not examples:
        raise ValueError("cannot split an empty PAC dialogue dataset")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")

    # Preserve both action labels and the proactive-vs-incoming dialogue mode.
    # Initiative prompts use a different message shape and must appear in held-out
    # evaluation instead of disappearing inside the much larger NONE class.
    grouped_indices: dict[tuple[str, str, str], list[int]] = {}
    for index, (prompt, completion) in enumerate(examples):
        try:
            payload = json.loads(completion)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid structured target at example {index}") from error
        action = payload.get("action") if isinstance(payload, dict) else None
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"unsupported action target at example {index}: {action!r}")
        message = _message_from_prompt(prompt)
        interaction_type = "initiative" if message.startswith("Speak to ") else "incoming"
        if interaction_type == "initiative":
            reply = payload.get("reply") if isinstance(payload, dict) else ""
            initiative_mode = "silence" if isinstance(reply, str) and reply.strip().casefold() == "[silence]" else "speech"
        else:
            initiative_mode = "standard"
        grouped_indices.setdefault((action, interaction_type, initiative_mode), []).append(index)

    rng = random.Random(seed)
    validation_set: set[int] = set()
    for group in sorted(grouped_indices):
        indices = grouped_indices[group].copy()
        rng.shuffle(indices)
        if len(indices) < 2:
            continue
        validation_count = max(1, int(round(len(indices) * validation_fraction)))
        validation_count = min(validation_count, len(indices) - 1)
        validation_set.update(indices[:validation_count])

    if not validation_set and len(examples) > 1:
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        validation_set.add(indices[0])

    train = [row for index, row in enumerate(examples) if index not in validation_set]
    validation = [row for index, row in enumerate(examples) if index in validation_set]
    return train, validation



def action_class_loss_weights(
    examples: list[tuple[str, str]]
) -> dict[str, float]:
    """Give each represented action class equal total loss contribution."""
    if not examples:
        raise ValueError("cannot weight an empty PAC dialogue dataset")
    counts: dict[str, int] = {}
    for index, (_, completion) in enumerate(examples):
        try:
            payload = json.loads(completion)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid structured target at example {index}") from error
        action = payload.get("action") if isinstance(payload, dict) else None
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"unsupported action target at example {index}: {action!r}")
        counts[action] = counts.get(action, 0) + 1
    represented_classes = len(counts)
    total_examples = len(examples)
    return {
        action: total_examples / (represented_classes * count)
        for action, count in counts.items()
    }

def dialogue_training_group_key(prompt: str, completion: str) -> str:
    try:
        payload = json.loads(completion)
    except json.JSONDecodeError as error:
        raise ValueError("invalid structured target for dialogue loss weighting") from error
    action = payload.get("action") if isinstance(payload, dict) else None
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"unsupported action target for dialogue loss weighting: {action!r}")

    message = _message_from_prompt(prompt)
    if message.startswith("Speak to "):
        reply = payload.get("reply") if isinstance(payload, dict) else ""
        mode = (
            "initiative_silence"
            if isinstance(reply, str) and reply.strip().casefold() == "[silence]"
            else "initiative_speech"
        )
    else:
        mode = "incoming"
    return f"{action}:{mode}"


def dialogue_training_group_loss_weights(
    examples: list[tuple[str, str]]
) -> dict[str, float]:
    """Keep action classes balanced and split NONE weight across its dialogue modes."""
    if not examples:
        raise ValueError("cannot weight an empty PAC dialogue dataset")

    action_weights = action_class_loss_weights(examples)
    action_counts: dict[str, int] = {}
    group_counts: dict[str, int] = {}
    for prompt, completion in examples:
        payload = json.loads(completion)
        action = payload["action"]
        group = dialogue_training_group_key(prompt, completion)
        action_counts[action] = action_counts.get(action, 0) + 1
        group_counts[group] = group_counts.get(group, 0) + 1

    groups_per_action: dict[str, int] = {}
    for group in group_counts:
        action = group.split(":", 1)[0]
        groups_per_action[action] = groups_per_action.get(action, 0) + 1

    # Preserve the equal total contribution of each action class, then split
    # that class's contribution evenly across its represented dialogue modes.
    return {
        group: action_weights[group.split(":", 1)[0]]
        * action_counts[group.split(":", 1)[0]]
        / (groups_per_action[group.split(":", 1)[0]] * count)
        for group, count in group_counts.items()
    }


def score_action_predictions(
    expected_actions: list[str], predicted_actions: list[str | None]
) -> dict[str, object]:
    if len(expected_actions) != len(predicted_actions):
        raise ValueError("expected and predicted action counts must match")
    if any(action not in ALLOWED_ACTIONS for action in expected_actions):
        raise ValueError("expected actions must belong to the PAC action contract")

    per_action: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    for action in sorted(ALLOWED_ACTIONS):
        support = sum(expected == action for expected in expected_actions)
        predicted = sum(actual == action for actual in predicted_actions)
        true_positive = sum(
            expected == action and actual == action
            for expected, actual in zip(expected_actions, predicted_actions)
        )
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_action[action] = {
            "support": support,
            "predicted": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if support:
            f1_scores.append(f1)

    correct = sum(expected == actual for expected, actual in zip(expected_actions, predicted_actions))
    count = len(expected_actions)
    return {
        "examples": count,
        "accuracy": correct / count if count else 0.0,
        "macro_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "per_action": per_action,
    }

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


def evaluate_generation(model, tokenizer, examples, device, limit=0) -> dict[str, object]:
    model.eval()
    selected = examples if limit <= 0 else examples[: min(limit, len(examples))]
    valid_json = 0
    valid_schema = 0
    nonempty_reply = 0
    valid_action = 0
    exact_input_echo = 0
    replies: list[str] = []
    assistant_style_replies = 0
    expected_actions: list[str] = []
    predicted_actions: list[str | None] = []
    samples: list[dict[str, str]] = []
    sampled_groups: dict[str, int] = {}
    interaction_counts: dict[str, dict[str, int]] = {}
    interaction_replies: dict[str, list[str]] = {}

    for prompt, expected in selected:
        source_message = _message_from_prompt(prompt)
        interaction_type = "initiative" if source_message.startswith("Speak to ") else "incoming"
        bucket = interaction_counts.setdefault(interaction_type, {
            "examples": 0,
            "valid_json": 0,
            "valid_schema": 0,
            "spoken_replies": 0,
            "silence_replies": 0,
            "assistant_style_replies": 0,
            "expected_silences": 0,
            "correct_silences": 0,
            "predicted_silences": 0,
        })
        bucket["examples"] += 1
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
        payload = parse_structured_output(text)
        candidate_reply = text
        schema_ok = False
        expected_payload = parse_structured_output(expected)
        expected_action = (
            expected_payload.get("action") if expected_payload is not None else None
        )
        if expected_action not in ALLOWED_ACTIONS:
            raise ValueError("held-out PAC example has an invalid expected action label")
        expected_reply = expected_payload.get("reply") if expected_payload is not None else ""
        expected_silence = isinstance(expected_reply, str) and expected_reply.strip().casefold() == "[silence]"
        if expected_silence:
            bucket["expected_silences"] += 1
        predicted_action: str | None = None
        if payload is not None:
            valid_json += 1
            bucket["valid_json"] += 1
            reply = payload.get("reply")
            action = payload.get("action")
            if isinstance(action, str) and action in ALLOWED_ACTIONS:
                valid_action += 1
                predicted_action = action
            if isinstance(reply, str) and reply.strip():
                candidate_reply = reply.strip()
                if candidate_reply.casefold() == "[silence]":
                    bucket["silence_replies"] += 1
                    bucket["predicted_silences"] += 1
                    if expected_silence:
                        bucket["correct_silences"] += 1
                else:
                    nonempty_reply += 1
                    bucket["spoken_replies"] += 1
                    replies.append(candidate_reply.casefold())
                    interaction_replies.setdefault(interaction_type, []).append(candidate_reply.casefold())
                    lowered = candidate_reply.casefold()
                    if any(phrase in lowered for phrase in (
                        "as an ai", "as a language model", "how can i assist",
                        "how may i help", "i can help you with that", "certainly, i can help",
                    )):
                        assistant_style_replies += 1
                        bucket["assistant_style_replies"] += 1
            schema_ok = is_valid_payload_schema(payload)
            if schema_ok:
                valid_schema += 1
                bucket["valid_schema"] += 1

        expected_actions.append(expected_action)
        predicted_actions.append(predicted_action)
        normalised_source = _normalise_for_echo(source_message)
        normalised_reply = _normalise_for_echo(candidate_reply)
        if normalised_source and normalised_reply == normalised_source:
            exact_input_echo += 1

        # Keep samples for every action and each interaction mode so proactive
        # outputs remain visible in the report beside incoming-message replies.
        reply_kind = "silence" if expected_silence else "spoken"
        sample_group = f"{expected_action}:{interaction_type}:{reply_kind}"
        if sampled_groups.get(sample_group, 0) < 3:
            samples.append({
                "interaction_type": interaction_type,
                "expected_silence": str(expected_silence).lower(),
                "message": source_message[:140],
                "expected": expected[:180],
                "generated": candidate_reply[:200],
                "expected_action": expected_action,
                "predicted_action": predicted_action or "INVALID_OR_MISSING",
                "valid_json": str(payload is not None).lower(),
                "valid_schema": str(schema_ok).lower(),
            })
            sampled_groups[sample_group] = sampled_groups.get(sample_group, 0) + 1

    denominator = float(len(selected)) if selected else 1.0
    interaction_quality: dict[str, dict[str, float | int]] = {}
    for interaction_type, counts in interaction_counts.items():
        count = max(1, counts["examples"])
        spoken = counts["spoken_replies"]
        interaction_quality[interaction_type] = {
            "examples": counts["examples"],
            "valid_json_rate": counts["valid_json"] / count,
            "valid_schema_rate": counts["valid_schema"] / count,
            "nonempty_reply_rate": spoken / count,
            "silence_rate": counts["silence_replies"] / count,
            "expected_silence_examples": counts["expected_silences"],
            "silence_precision": counts["correct_silences"] / max(1, counts["predicted_silences"]),
            "silence_recall": counts["correct_silences"] / max(1, counts["expected_silences"]),
            "assistant_style_reply_rate": counts["assistant_style_replies"] / max(1, spoken),
            "unique_reply_rate": len(set(interaction_replies.get(interaction_type, []))) / max(1, spoken),
        }

    return {
        "examples": len(selected),
        "valid_json_rate": valid_json / denominator,
        "valid_schema_rate": valid_schema / denominator,
        "nonempty_reply_rate": nonempty_reply / denominator,
        "valid_action_rate": valid_action / denominator,
        "action_classification": score_action_predictions(expected_actions, predicted_actions),
        "interaction_quality": interaction_quality,
        "unique_reply_rate": len(set(replies)) / max(1, len(replies)),
        "assistant_style_reply_rate": assistant_style_replies / max(1, len(replies)),
        "exact_input_echo_rate": exact_input_echo / denominator,
        "samples": samples,
    }

def accumulation_group_example_count(
    total_examples: int,
    batch_index: int,
    micro_batch_size: int,
    gradient_accumulation: int,
) -> int:
    """Return the real sample count used to normalize the current optimizer step."""
    if total_examples < 1 or batch_index < 0:
        raise ValueError("total_examples must be positive and batch_index must not be negative")
    if micro_batch_size < 1 or gradient_accumulation < 1:
        raise ValueError("micro_batch_size and gradient_accumulation must be positive")
    if gradient_accumulation % micro_batch_size != 0:
        raise ValueError("gradient_accumulation must be divisible by micro_batch_size")

    batches_per_step = gradient_accumulation // micro_batch_size
    group_start = (batch_index // batches_per_step) * gradient_accumulation
    if group_start >= total_examples:
        raise ValueError("batch_index is outside the training data")
    return min(gradient_accumulation, total_examples - group_start)


def weighted_causal_lm_batch_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: list[float],
    gradient_accumulation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a per-example weighted causal-LM loss while ignoring padded labels."""
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("batched PAC language logits/labels have invalid dimensions")
    if logits.shape[:2] != labels.shape:
        raise ValueError("batched PAC language logits and labels do not align")
    if len(sample_weights) != labels.shape[0]:
        raise ValueError("one PAC loss weight is required per batched dialogue")
    if gradient_accumulation < 1:
        raise ValueError("gradient_accumulation must be positive")
    if labels.shape[1] < 2:
        raise ValueError("batched PAC dialogue must contain at least two tokens")

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    token_losses = F.cross_entropy(
        shift_logits.transpose(1, 2),
        shift_labels,
        ignore_index=-100,
        reduction="none",
    )
    supervised_tokens = (shift_labels != -100).sum(dim=1).clamp_min(1)
    per_example_losses = token_losses.sum(dim=1) / supervised_tokens
    weights = torch.tensor(
        sample_weights,
        dtype=per_example_losses.dtype,
        device=per_example_losses.device,
    )
    weighted_loss = torch.sum(per_example_losses * weights) / gradient_accumulation
    return weighted_loss, per_example_losses


def train(
    dataset: Path,
    output: Path,
    *,
    base_model: str = BASE_MODEL,
    epochs: int = 4,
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

    class_loss_weights = action_class_loss_weights(train_examples)
    dialogue_group_loss_weights = dialogue_training_group_loss_weights(train_examples)
    encoded_train = [
        (
            *encode_dialogue(tokenizer, prompt, completion, max_sequence_length),
            dialogue_group_loss_weights[dialogue_training_group_key(prompt, completion)],
        )
        for prompt, completion in train_examples
    ]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    accumulation = gradient_accumulation
    micro_batch_size = max(
        size for size in range(1, min(4, accumulation) + 1)
        if accumulation % size == 0
    )
    accumulation_batches = accumulation // micro_batch_size
    history: list[dict[str, float]] = []
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(encoded_train)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        optimizer_steps = 0
        processed_examples = 0
        batch_count = (len(encoded_train) + micro_batch_size - 1) // micro_batch_size
        for batch_index, batch_start in enumerate(range(0, len(encoded_train), micro_batch_size)):
            examples = encoded_train[batch_start:batch_start + micro_batch_size]
            maximum_batch_length = max(len(row[0]) for row in examples)
            input_ids = torch.full(
                (len(examples), maximum_batch_length),
                tokenizer.pad_token_id,
                dtype=torch.long,
            )
            labels = torch.full(
                (len(examples), maximum_batch_length),
                -100,
                dtype=torch.long,
            )
            attention_mask = torch.zeros_like(input_ids)
            sample_weights: list[float] = []
            for row_index, (input_values, label_values, action_weight) in enumerate(examples):
                sequence_length = len(input_values)
                input_ids[row_index, :sequence_length] = torch.tensor(input_values, dtype=torch.long)
                labels[row_index, :sequence_length] = torch.tensor(label_values, dtype=torch.long)
                attention_mask[row_index, :sequence_length] = 1
                sample_weights.append(action_weight)

            output_values = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            accumulation_divisor = accumulation_group_example_count(
                len(encoded_train), batch_index, micro_batch_size, accumulation
            )
            weighted_loss, per_example_losses = weighted_causal_lm_batch_loss(
                output_values.logits,
                labels,
                sample_weights,
                accumulation_divisor,
            )
            if not torch.isfinite(weighted_loss) or not torch.isfinite(per_example_losses).all():
                raise RuntimeError("PAC SmolLM2 fine-tuning produced a non-finite loss")
            weighted_loss.backward()
            running_loss += float(per_example_losses.detach().sum())
            processed_examples += len(examples)

            final_batch = batch_index == batch_count - 1
            if (batch_index + 1) % accumulation_batches == 0 or final_batch:
                clip_grad_norm_(trainable_parameters, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

            if processed_examples % 32 < len(examples) or final_batch:
                partial_loss = running_loss / max(1, processed_examples)
                print(
                    f"PAC SmolLM2 epoch {epoch + 1}/{epochs}: "
                    f"examples={processed_examples}/{len(encoded_train)}, "
                    f"mean_reply_loss={partial_loss:.4f}, optimizer_steps={optimizer_steps}",
                    flush=True,
                )

        epoch_loss = running_loss / max(1, len(encoded_train))
        history.append({
            "epoch": float(epoch + 1),
            "mean_reply_loss": epoch_loss,
            "optimizer_steps": float(optimizer_steps),
        })
        print(
            f"PAC SmolLM2 epoch {epoch + 1}/{epochs} complete: "
            f"mean_reply_loss={epoch_loss:.4f}, optimizer_steps={optimizer_steps}, "
            f"micro_batch_size={micro_batch_size}, gradient_accumulation={accumulation}",
            flush=True,
        )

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
        "action_class_loss_weights": class_loss_weights,
        "dialogue_group_loss_weights": dialogue_group_loss_weights,
        "training_loss_weighting": (
            "equal total contribution per action class; split NONE equally across "
            "incoming, proactive speech and proactive silence"
        ),
        "epochs": epochs,
        "max_sequence_length": max_sequence_length,
        "micro_batch_size": micro_batch_size,
        "effective_batch_size": accumulation,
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
    parser.add_argument("--epochs", type=int, default=4)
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

    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: list[float],
    gradient_accumulation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a per-example weighted causal-LM loss while ignoring padded labels."""
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("batched PAC language logits/labels have invalid dimensions")
    if logits.shape[:2] != labels.shape:
        raise ValueError("batched PAC language logits and labels do not align")
    if len(sample_weights) != labels.shape[0]:
        raise ValueError("one PAC loss weight is required per batched dialogue")
    if gradient_accumulation < 1:
        raise ValueError("gradient_accumulation must be positive")
    if labels.shape[1] < 2:
        raise ValueError("batched PAC dialogue must contain at least two tokens")

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    token_losses = F.cross_entropy(
        shift_logits.transpose(1, 2),
        shift_labels,
        ignore_index=-100,
        reduction="none",
    )
    supervised_tokens = (shift_labels != -100).sum(dim=1).clamp_min(1)
    per_example_losses = token_losses.sum(dim=1) / supervised_tokens
    weights = torch.tensor(
        sample_weights,
        dtype=per_example_losses.dtype,
        device=per_example_losses.device,
    )
    weighted_loss = torch.sum(per_example_losses * weights) / gradient_accumulation
    return weighted_loss, per_example_losses


def train(
    dataset: Path,
    output: Path,
    *,
    base_model: str = BASE_MODEL,
    epochs: int = 4,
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

    class_loss_weights = action_class_loss_weights(train_examples)
    dialogue_group_loss_weights = dialogue_training_group_loss_weights(train_examples)
    encoded_train = [
        (
            *encode_dialogue(tokenizer, prompt, completion, max_sequence_length),
            dialogue_group_loss_weights[dialogue_training_group_key(prompt, completion)],
        )
        for prompt, completion in train_examples
    ]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    accumulation = gradient_accumulation
    micro_batch_size = max(
        size for size in range(1, min(4, accumulation) + 1)
        if accumulation % size == 0
    )
    accumulation_batches = accumulation // micro_batch_size
    history: list[dict[str, float]] = []
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(encoded_train)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        optimizer_steps = 0
        processed_examples = 0
        batch_count = (len(encoded_train) + micro_batch_size - 1) // micro_batch_size
        for batch_index, batch_start in enumerate(range(0, len(encoded_train), micro_batch_size)):
            examples = encoded_train[batch_start:batch_start + micro_batch_size]
            maximum_batch_length = max(len(row[0]) for row in examples)
            input_ids = torch.full(
                (len(examples), maximum_batch_length),
                tokenizer.pad_token_id,
                dtype=torch.long,
            )
            labels = torch.full(
                (len(examples), maximum_batch_length),
                -100,
                dtype=torch.long,
            )
            attention_mask = torch.zeros_like(input_ids)
            sample_weights: list[float] = []
            for row_index, (input_values, label_values, action_weight) in enumerate(examples):
                sequence_length = len(input_values)
                input_ids[row_index, :sequence_length] = torch.tensor(input_values, dtype=torch.long)
                labels[row_index, :sequence_length] = torch.tensor(label_values, dtype=torch.long)
                attention_mask[row_index, :sequence_length] = 1
                sample_weights.append(action_weight)

            output_values = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            weighted_loss, per_example_losses = weighted_causal_lm_batch_loss(
                output_values.logits,
                labels,
                sample_weights,
                accumulation,
            )
            if not torch.isfinite(weighted_loss) or not torch.isfinite(per_example_losses).all():
                raise RuntimeError("PAC SmolLM2 fine-tuning produced a non-finite loss")
            weighted_loss.backward()
            running_loss += float(per_example_losses.detach().sum())
            processed_examples += len(examples)

            final_batch = batch_index == batch_count - 1
            if (batch_index + 1) % accumulation_batches == 0 or final_batch:
                clip_grad_norm_(trainable_parameters, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

            if processed_examples % 32 < len(examples) or final_batch:
                partial_loss = running_loss / max(1, processed_examples)
                print(
                    f"PAC SmolLM2 epoch {epoch + 1}/{epochs}: "
                    f"examples={processed_examples}/{len(encoded_train)}, "
                    f"mean_reply_loss={partial_loss:.4f}, optimizer_steps={optimizer_steps}",
                    flush=True,
                )

        epoch_loss = running_loss / max(1, len(encoded_train))
        history.append({
            "epoch": float(epoch + 1),
            "mean_reply_loss": epoch_loss,
            "optimizer_steps": float(optimizer_steps),
        })
        print(
            f"PAC SmolLM2 epoch {epoch + 1}/{epochs} complete: "
            f"mean_reply_loss={epoch_loss:.4f}, optimizer_steps={optimizer_steps}, "
            f"micro_batch_size={micro_batch_size}, gradient_accumulation={accumulation}",
            flush=True,
        )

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
        "action_class_loss_weights": class_loss_weights,
        "dialogue_group_loss_weights": dialogue_group_loss_weights,
        "training_loss_weighting": (
            "equal total contribution per action class; split NONE equally across "
            "incoming, proactive speech and proactive silence"
        ),
        "epochs": epochs,
        "max_sequence_length": max_sequence_length,
        "micro_batch_size": micro_batch_size,
        "effective_batch_size": accumulation,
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
    parser.add_argument("--epochs", type=int, default=4)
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

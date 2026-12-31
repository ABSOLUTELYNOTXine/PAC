from __future__ import annotations

import argparse
import json
import math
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
MAX_SEQUENCE_LENGTH = 1024
CPU_MICRO_BATCH_SIZE = 1
MAX_NEW_TOKENS = 128
GENERATION_TEMPERATURE = 0.74
GENERATION_TOP_P = 0.90
GENERATION_TOP_K = 32
GENERATION_REPETITION_PENALTY = 1.08
ACTION_TOKEN_LOSS_WEIGHT = 8.0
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



EXECUTABLE_ACTIONS = frozenset({
    "NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM",
})
MAX_INTENT_TEXT_CHARS = 256
MAX_REVIEW_INTENT_CHARS = 240
LEGACY_PAYLOAD_KEYS = frozenset({"reply", "action", "report_person", "report_sentiment"})
REVIEW_PAYLOAD_KEYS = LEGACY_PAYLOAD_KEYS | frozenset({
    "intent_decision", "reviewed_intent", "revised_intent",
})
INTENTION_REVIEW_DECISIONS = frozenset({"NONE", "PROPOSE", "ADOPT", "ABANDON", "REVISE"})

OUTPUT_CONTRACT = """TASK=reply-json
OUTPUT=Return exactly one JSON object with these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent, report_person, report_sentiment, reply.
intent_decision must be NONE, ADOPT, ABANDON or REVISE. Use NONE when no existing proposal is being reviewed.
reviewed_intent must exactly match one entry in INTENTIONS. Use an empty string when intent_decision is NONE. Never invent a review target.
revised_intent must contain a concise replacement only when intent_decision is REVISE; otherwise use an empty string.
ADOPT retains the selected proposal as a continuing personal goal, not an instruction to execute it. ADOPT is valid only for an entry whose status is CONSIDERED. For status=ADOPTED, do not choose ADOPT again; choose ABANDON, REVISE or NONE. ABANDON stops pursuing it while preserving its history. REVISE abandons the old wording and stores the replacement as a new proposal.
Review decisions concern an existing item in INTENTIONS. The action field remains your immediate intention for this turn.
The action field is a short free-form description of your immediate intention, or a concise label when that is clearer. It is not a closed enumeration and does not require a special naming format.
Use NONE when you have no immediate action you currently intend to take. FOLLOW_SPEAKER, STOP and COLLECT_VISIBLE_ITEM are currently implemented Minecraft actions, not a limit on the intentions you may express.
When another grounded intention better describes your decision, describe it naturally, for example "move closer to the river", "craft an oak door", "warn Flint about the cave" or "retreat toward the others". These examples are illustrative, not exhaustive.
An action description is an intention proposal, not permission to execute an arbitrary game effect. Unimplemented intentions remain valid proposals and are not executed by guessing.
For incoming messages:
- FOLLOW_SPEAKER means leave this spot and accompany the speaker or travel with them. Choose it only when you independently decide to accompany them.
- STOP means remain at the current position and stop moving. Choose it only when you decide to hold your position.
- COLLECT_VISIBLE_ITEM means pick up an item. Choose it only when you decide to collect the real visible item named in the supplied context.
- NONE means no immediate action intention is being proposed. It does not mean agreement, obedience or acceptance.
Choose actions and reviews based on the whole context, your current goals, observations and relationships. You may refuse, postpone or reinterpret requests. Never infer approval from a request.
The reply field must be one plain JSON string containing one or two short natural spoken sentences, or exactly [SILENCE] when you deliberately choose not to speak. Silence is a valid communicative choice and does not erase a separately selected action or intention review.
Never put an object, array, action label, or second JSON structure inside reply.
Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
Set report_sentiment to negative only for a grounded warning about that named person. Otherwise use neutral and an empty report_person.
Do not add Markdown, explanations, extra fields, or text before or after the JSON object."""

INITIATIVE_OUTPUT_CONTRACT = """TASK=reply-json
OUTPUT=Return exactly one JSON object with these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent, report_person, report_sentiment, reply.
intent_decision must be NONE, ADOPT, ABANDON or REVISE. Use NONE when no existing proposal is being reviewed.
reviewed_intent must exactly match one entry in INTENTIONS. Use an empty string when intent_decision is NONE. Never invent a review target.
revised_intent must contain a concise replacement only when intent_decision is REVISE; otherwise use an empty string.
ADOPT retains the selected proposal as a continuing personal goal, not an instruction to execute it. ADOPT is valid only for an entry whose status is CONSIDERED. For status=ADOPTED, do not choose ADOPT again; choose ABANDON, REVISE or NONE. ABANDON stops pursuing it while preserving its history. REVISE abandons the old wording and stores the replacement as a new proposal.
Review decisions concern an existing item in INTENTIONS. The action field remains your immediate intention for this turn.
The action field may contain a short, free-form description of an intention you independently choose, or NONE when you have no immediate intention. The known Minecraft actions are not an exhaustive vocabulary. New descriptions are proposals and are retained without being executed by guesswork.
The reply field must be one plain JSON string. Use one or two short natural spoken sentences when you have something useful to share that is grounded in personal memory, recent conversation, current activity, or current perception.
Use exactly [SILENCE] when you deliberately choose not to speak or have no useful grounded information to share. Silence does not erase an independently selected action or intention review.
Set report_person only when deliberately passing on a grounded warning about a named person; use that person's exact name. Otherwise use an empty string.
Set report_sentiment to negative only for a grounded warning about that named person. Otherwise use neutral and an empty report_person.
Do not put an object or nested JSON inside reply. Do not add Markdown, explanations, extra fields, or text before or after the JSON object."""


INTERNAL_REVIEW_OUTPUT_CONTRACT = """TASK=reply-json
OUTPUT=Return exactly one JSON object with these seven string fields in this order: action, intent_decision, reviewed_intent, revised_intent, report_person, report_sentiment, reply.
This is private internal deliberation. It is not a message to a player or another subject.
action must be exactly NONE. Do not select a motor action or propose a new immediate action during this review.
intent_decision must be NONE, PROPOSE, ADOPT, ABANDON or REVISE.
Use NONE when no change is warranted. Use PROPOSE to form one new personal intention; leave reviewed_intent empty and put the new wording in revised_intent.
For ADOPT, ABANDON or REVISE, reviewed_intent must exactly match one entry in INTENTIONS. Never invent a review target.
For REVISE, revised_intent replaces the old wording. For PROPOSE, revised_intent is a new goal that is not already listed. For NONE, ADOPT and ABANDON, revised_intent must be empty.
ADOPT is valid only for status=CONSIDERED and means retain the intention as a personal goal, not execute it. For status=ADOPTED, do not choose ADOPT again. ABANDON ends pursuit while preserving history. REVISE replaces the old wording and stores the replacement as a new proposal.
PROPOSE is permitted even when INTENTIONS is empty. Form a new goal only when current needs, memories, uncertainty or motivation give a grounded reason. A proposal is not attempted or completed.
Review a goal only when your own current priorities, available evidence, or recent experience give you a reason to keep, drop or revise it. Do not manufacture a change merely because a review was requested.
reply must be exactly [SILENCE]. This review is private and must never produce spoken text.
report_person must be empty and report_sentiment must be neutral.
Never add Markdown, explanations, extra fields, or text outside the JSON object."""


def training_prompt(prompt: str) -> str:
    """Build a mode-specific prompt matching the in-game output contract."""
    prefix = prompt.strip()
    context_defaults = (
        ("AFFECT=", "AFFECT=unknown"),
        ("MOTIVATION=", "MOTIVATION=unknown"),
        ("ATTENTION=", "ATTENTION=idle"),
        ("INTENTIONS=", "INTENTIONS=No proposed intentions are currently awaiting review."),
        ("VISIBLE_COLLECTIBLE_ITEM=", "VISIBLE_COLLECTIBLE_ITEM=none"),
    )
    for marker, line in context_defaults:
        if marker in prefix:
            continue
        if "\nMESSAGE=" in prefix:
            prefix = prefix.replace(
                "\nMESSAGE=",
                f"\n{line}\nMESSAGE=",
                1,
            )
        elif "\nTASK=reply-json" in prefix:
            prefix = prefix.replace(
                "\nTASK=reply-json",
                f"\n{line}\nTASK=reply-json",
                1,
            )
        else:
            prefix += f"\n{line}"

    message = _message_from_prompt(prefix)
    if "MODE=private-intention-review" in prefix:
        contract = INTERNAL_REVIEW_OUTPUT_CONTRACT
    elif message.startswith("Speak to "):
        contract = INITIATIVE_OUTPUT_CONTRACT
    else:
        contract = OUTPUT_CONTRACT
    if "TASK=reply-json" in prefix:
        prefix = prefix.split("TASK=reply-json", 1)[0].rstrip()
    return f"{prefix}\n{contract}"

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


def is_valid_intent_text(value: object) -> bool:
    """Accept concise free-form intention text, not only machine-like action labels."""
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", value)
    normalized = " ".join(normalized.split())
    return 0 < len(normalized) <= MAX_INTENT_TEXT_CHARS


def normalize_intent_text(value: str) -> str:
    """Collapse whitespace and canonicalize only the executable action names."""
    if not is_valid_intent_text(value):
        raise ValueError(f"invalid PAC intention text: {value!r}")
    normalized = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", value)
    normalized = " ".join(normalized.split())
    for action in EXECUTABLE_ACTIONS:
        if normalized.casefold() == action.casefold():
            return action
    return normalized


def _valid_review_fields(payload: dict[str, object]) -> bool:
    decision = payload.get("intent_decision", "NONE")
    reviewed = payload.get("reviewed_intent", "")
    revised = payload.get("revised_intent", "")
    if not isinstance(decision, str) or decision not in INTENTION_REVIEW_DECISIONS:
        return False
    if not isinstance(reviewed, str) or not isinstance(revised, str):
        return False
    if len(reviewed) > MAX_REVIEW_INTENT_CHARS or len(revised) > MAX_REVIEW_INTENT_CHARS:
        return False
    if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in reviewed + revised):
        return False
    if decision == "NONE":
        return not reviewed.strip() and not revised.strip()
    if decision == "PROPOSE":
        return not reviewed.strip() and is_valid_intent_text(revised)
    if decision in {"ADOPT", "ABANDON"}:
        return (
            is_valid_intent_text(reviewed)
            and len(reviewed.strip()) <= MAX_REVIEW_INTENT_CHARS
            and not revised.strip()
        )
    if decision == "REVISE":
        return (
            is_valid_intent_text(reviewed)
            and is_valid_intent_text(revised)
            and len(reviewed.strip()) <= MAX_REVIEW_INTENT_CHARS
            and len(revised.strip()) <= MAX_REVIEW_INTENT_CHARS
            and reviewed.strip().casefold() != revised.strip().casefold()
        )
    return False


def is_valid_payload_schema(payload: dict[str, object] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    keys = set(payload)
    if keys != LEGACY_PAYLOAD_KEYS and keys != REVIEW_PAYLOAD_KEYS:
        return False
    reply = payload.get("reply")
    action = payload.get("action")
    person = payload.get("report_person")
    sentiment = payload.get("report_sentiment")
    if not isinstance(reply, str) or not reply.strip():
        return False
    reply_text = reply.strip()
    if reply_text.casefold() in {"undefined", "null", "n/a", "tbd", "placeholder"}:
        return False
    if reply_text.startswith("{") or (
        reply_text.startswith("[") and reply_text.casefold() != "[silence]"
    ):
        return False
    if not is_valid_intent_text(action):
        return False
    if not isinstance(person, str) or not isinstance(sentiment, str) or sentiment not in {"neutral", "negative"}:
        return False
    if sentiment == "negative" and not person.strip():
        return False
    if sentiment == "neutral" and person.strip():
        return False
    return keys == LEGACY_PAYLOAD_KEYS or _valid_review_fields(payload)


def is_valid_review_payload_schema(payload: dict[str, object] | None) -> bool:
    return (
        isinstance(payload, dict)
        and set(payload) == REVIEW_PAYLOAD_KEYS
        and is_valid_payload_schema(payload)
    )

def _message_from_prompt(prompt: str) -> str:
    if "MESSAGE=" not in prompt:
        return ""
    return prompt.split("MESSAGE=", 1)[1].split("\nTASK=", 1)[0].strip()


def _recent_conversation_from_prompt(prompt: str) -> str:
    if "RECENT_CONVERSATION=" not in prompt:
        return ""
    return prompt.split("RECENT_CONVERSATION=", 1)[1].split("\nMESSAGE=", 1)[0].strip()


def _has_recent_conversation_context(prompt: str) -> bool:
    context = " ".join(_recent_conversation_from_prompt(prompt).casefold().split())
    if not context:
        return False
    return not context.startswith((
        "no recent conversation",
        "no recent dialogue history",
        "no prior conversation",
        "none",
    ))


def _normalise_for_echo(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def review_target_status(prompt: str, payload: dict[str, object]) -> str | None:
    """Return the status of the exact review target visible in the prompt."""
    decision = payload.get("intent_decision", "NONE")
    if decision == "NONE":
        return None
    if decision == "PROPOSE":
        revised = payload.get("revised_intent")
        if "MODE=private-intention-review" not in prompt:
            raise ValueError("PROPOSE is only valid during private intention review")
        if not isinstance(revised, str) or not is_valid_intent_text(revised):
            raise ValueError("PROPOSE must contain a valid new personal intention")
        section = prompt.split("INTENTIONS=", 1)[1].split("\n", 1)[0] if "INTENTIONS=" in prompt else ""
        existing = [
            line.split("intention=", 1)[1].strip()
            for line in section.split(" | ") if "intention=" in line
        ]
        if revised.strip() in existing:
            raise ValueError("PROPOSE must not duplicate an intention already in context")
        return None
    reviewed = payload.get("reviewed_intent")
    if not isinstance(reviewed, str) or not reviewed.strip():
        raise ValueError("review decision must name an existing intention")
    if "INTENTIONS=" not in prompt:
        raise ValueError("review decision has no INTENTIONS context")
    section = prompt.split("INTENTIONS=", 1)[1].split("\n", 1)[0]
    for line in section.split(" | "):
        if "intention=" not in line or "status=" not in line:
            continue
        status = line.split("status=", 1)[1].split(";", 1)[0].strip()
        target = line.split("intention=", 1)[1].strip()
        if target == reviewed:
            if status not in {"CONSIDERED", "ADOPTED"}:
                break
            if decision == "ADOPT" and status != "CONSIDERED":
                raise ValueError("ADOPT is only valid for a CONSIDERED intention")
            return status
    raise ValueError("reviewed intention is not present in the prompt's INTENTIONS context")


def is_valid_private_review_payload(prompt: str, payload: dict[str, object]) -> bool:
    private_mode = "MODE=private-intention-review" in prompt
    decision = payload.get("intent_decision", "NONE")
    if not private_mode and decision == "PROPOSE":
        return False
    if not private_mode:
        return True
    return (
        payload.get("action") == "NONE"
        and payload.get("reply") == "[SILENCE]"
        and payload.get("report_person") == ""
        and payload.get("report_sentiment") == "neutral"
    )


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
        if not is_valid_private_review_payload(prompt, payload):
            raise ValueError(f"private intention review must use NONE action, SILENCE reply and empty social-report fields at corpus line {line_number}")
        if payload.get("intent_decision", "NONE") != "NONE":
            try:
                review_target_status(prompt, payload)
            except ValueError as error:
                raise ValueError(
                    f"review target is not present and eligible in prompt at corpus line {line_number}: {error}"
                ) from error
        # The runtime asks the model to choose an open-vocabulary intent label
        # before its spoken reply, so canonicalise legacy rows to that order.
        canonical_payload = {
            "action": normalize_intent_text(payload["action"]),
            "intent_decision": payload.get("intent_decision", "NONE"),
            "reviewed_intent": payload.get("reviewed_intent", ""),
            "revised_intent": payload.get("revised_intent", ""),
            "report_person": payload["report_person"],
            "report_sentiment": payload["report_sentiment"],
            "reply": payload["reply"],
        }
        examples.append((
            training_prompt(prompt),
            json.dumps(canonical_payload, ensure_ascii=False),
        ))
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

    # Keep implemented motor actions separate, but treat free-form intent
    # descriptions as one open class so varied wording can still reach holdout.
    # Initiative prompts retain their own speech/silence strata.
    grouped_indices: dict[tuple[str, str, str, str, str], list[int]] = {}
    for index, (prompt, completion) in enumerate(examples):
        try:
            payload = json.loads(completion)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid structured target at example {index}") from error
        action = payload.get("action") if isinstance(payload, dict) else None
        if not is_valid_intent_text(action):
            raise ValueError(f"unsupported action target at example {index}: {action!r}")
        action_group = intention_loss_class(action)
        message = _message_from_prompt(prompt)
        if "MODE=private-intention-review" in prompt:
            interaction_type = "internal_review"
        elif message.startswith("Speak to "):
            interaction_type = "initiative"
        elif _has_recent_conversation_context(prompt):
            interaction_type = "incoming_contextual"
        else:
            interaction_type = "incoming"
        if interaction_type == "initiative":
            reply = payload.get("reply") if isinstance(payload, dict) else ""
            initiative_mode = "silence" if isinstance(reply, str) and reply.strip().casefold() == "[silence]" else "speech"
        else:
            initiative_mode = "standard"
        review_decision = payload.get("intent_decision", "NONE")
        if not isinstance(review_decision, str) or review_decision not in INTENTION_REVIEW_DECISIONS:
            raise ValueError(f"unsupported intention review decision at example {index}: {review_decision!r}")
        review_status = "none"
        if review_decision != "NONE":
            review_status = review_target_status(prompt, payload).lower()
        grouped_indices.setdefault(
            (action_group, interaction_type, initiative_mode, review_decision, review_status), []
        ).append(index)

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



def intention_loss_class(value: str) -> str:
    """Balance implemented motor commands separately from open-vocabulary proposals."""
    normalized = normalize_intent_text(value)
    return normalized if normalized in EXECUTABLE_ACTIONS else "UNMAPPED_INTENT"


def action_class_loss_weights(
    examples: list[tuple[str, str]]
) -> dict[str, float]:
    """Balance known actions independently while treating free-form intentions as one open class."""
    if not examples:
        raise ValueError("cannot weight an empty PAC dialogue dataset")
    counts: dict[str, int] = {}
    for index, (_, completion) in enumerate(examples):
        try:
            payload = json.loads(completion)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid structured target at example {index}") from error
        action = payload.get("action") if isinstance(payload, dict) else None
        if not is_valid_intent_text(action):
            raise ValueError(f"unsupported action target at example {index}: {action!r}")
        group = intention_loss_class(action)
        counts[group] = counts.get(group, 0) + 1
    represented_classes = len(counts)
    total_examples = len(examples)
    return {
        group: total_examples / (represented_classes * count)
        for group, count in counts.items()
    }

def dialogue_training_group_key(prompt: str, completion: str) -> str:
    try:
        payload = json.loads(completion)
    except json.JSONDecodeError as error:
        raise ValueError("invalid structured target for dialogue loss weighting") from error
    action = payload.get("action") if isinstance(payload, dict) else None
    if not is_valid_intent_text(action):
        raise ValueError(f"unsupported action target for dialogue loss weighting: {action!r}")
    action_group = intention_loss_class(action)

    message = _message_from_prompt(prompt)
    if "MODE=private-intention-review" in prompt:
        mode = "internal_review"
    elif message.startswith("Speak to "):
        reply = payload.get("reply") if isinstance(payload, dict) else ""
        mode = (
            "initiative_silence"
            if isinstance(reply, str) and reply.strip().casefold() == "[silence]"
            else "initiative_speech"
        )
    elif _has_recent_conversation_context(prompt):
        mode = "incoming_contextual"
    else:
        mode = "incoming"
    return f"{action_group}:{mode}"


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
        action = intention_loss_class(payload["action"])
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
        raise ValueError("expected actions and predicted actions counts must match")
    if any(not is_valid_intent_text(action) for action in expected_actions):
        raise ValueError("expected actions must be valid PAC intention text")

    expected_actions = [normalize_intent_text(action).casefold() for action in expected_actions]
    predicted_actions = [
        normalize_intent_text(action).casefold() if is_valid_intent_text(action) else None
        for action in predicted_actions
    ]
    labels = set(expected_actions)
    labels.update(action for action in predicted_actions if action is not None)
    per_action: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    for action in sorted(labels):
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
        f1_scores.append(f1)

    correct = sum(expected == actual for expected, actual in zip(expected_actions, predicted_actions))
    count = len(expected_actions)
    return {
        "examples": count,
        "accuracy": correct / count if count else 0.0,
        "macro_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "per_action": per_action,
    }

def intention_token_priority_weight(intention: str, token_count: int) -> float:
    """Keep the extra loss budget fixed for free-form intention text."""
    if token_count < 1:
        raise ValueError("intention token count must be positive")
    normalized = normalize_intent_text(intention)
    if normalized in EXECUTABLE_ACTIONS - {"NONE"}:
        return ACTION_TOKEN_LOSS_WEIGHT
    return 1.0 + (ACTION_TOKEN_LOSS_WEIGHT - 1.0) / token_count


def review_token_priority_weight(token_count: int) -> float:
    """Give non-NONE review fields their own fixed extra-loss budget."""
    if token_count < 0:
        raise ValueError("review token count must not be negative")
    if token_count == 0:
        return 1.0
    return 1.0 + (ACTION_TOKEN_LOSS_WEIGHT - 1.0) / token_count


def action_value_token_mask(
    tokenizer,
    completion: str,
    input_ids: list[int],
    labels: list[int],
) -> list[bool]:
    """Mark the complete escaped JSON string that encodes the subject's intention."""
    match = re.search(r'"action"\s*:\s*"((?:\\.|[^"\\])*)"', completion)
    if match is None:
        raise ValueError("PAC target is missing an action intention field")
    try:
        action_value = json.loads('"' + match.group(1) + '"')
    except json.JSONDecodeError as error:
        raise ValueError("PAC target has a malformed action intention string") from error
    if not is_valid_intent_text(action_value):
        raise ValueError("PAC target is missing valid PAC intention text")

    encoded = tokenizer(
        completion,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    completion_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    if len(completion_ids) != len(offsets) or not completion_ids:
        raise ValueError("tokenizer returned invalid action-field offsets")

    supervised_start = next(
        (index for index, label in enumerate(labels) if label != -100),
        None,
    )
    if supervised_start is None:
        raise ValueError("PAC target contains no supervised tokens")
    if input_ids[supervised_start:supervised_start + len(completion_ids)] != completion_ids:
        raise ValueError(
            "chat-template completion tokens do not align with the raw JSON target"
        )

    action_mask = [False] * len(input_ids)
    action_start, action_end = match.span(1)
    for token_index, (offset_start, offset_end) in enumerate(offsets):
        if offset_end > action_start and offset_start < action_end:
            absolute_index = supervised_start + token_index
            if absolute_index >= len(labels) or labels[absolute_index] == -100:
                raise ValueError("PAC action token is outside the supervised target")
            action_mask[absolute_index] = True

    if not any(action_mask):
        raise ValueError("PAC action field produced no supervised tokenizer positions")
    return action_mask


def review_value_token_mask(
    tokenizer,
    completion: str,
    input_ids: list[int],
    labels: list[int],
) -> list[bool]:
    """Mark explicit review decisions and targets, excluding NONE turns."""
    try:
        payload = json.loads(completion)
    except json.JSONDecodeError as error:
        raise ValueError("PAC target is not valid JSON") from error
    if not isinstance(payload, dict) or not is_valid_review_payload_schema(payload):
        raise ValueError("PAC target has an invalid intention review schema")

    decision = payload["intent_decision"]
    review_mask = [False] * len(input_ids)
    if decision == "NONE":
        return review_mask

    if decision == "PROPOSE":
        fields = ["intent_decision", "revised_intent"]
    else:
        fields = ["intent_decision", "reviewed_intent"]
        if decision == "REVISE":
            fields.append("revised_intent")
    spans: list[tuple[int, int]] = []
    for field in fields:
        match = re.search(
            rf'"{re.escape(field)}"\s*:\s*"((?:\\.|[^"\\])*)"',
            completion,
        )
        if match is None:
            raise ValueError(f"PAC target is missing its {field} review field")
        try:
            value = json.loads('"' + match.group(1) + '"')
        except json.JSONDecodeError as error:
            raise ValueError(f"PAC target has a malformed {field} review field") from error
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"PAC target has an empty {field} review field")
        spans.append(match.span(1))

    encoded = tokenizer(
        completion,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    completion_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    if len(completion_ids) != len(offsets) or not completion_ids:
        raise ValueError("tokenizer returned invalid review-field offsets")

    supervised_start = next(
        (index for index, label in enumerate(labels) if label != -100),
        None,
    )
    if supervised_start is None:
        raise ValueError("PAC target contains no supervised tokens")
    if input_ids[supervised_start:supervised_start + len(completion_ids)] != completion_ids:
        raise ValueError("chat-template review tokens do not align with the raw JSON target")

    for token_index, (offset_start, offset_end) in enumerate(offsets):
        if any(offset_end > span_start and offset_start < span_end
               for span_start, span_end in spans):
            absolute_index = supervised_start + token_index
            if absolute_index >= len(labels) or labels[absolute_index] == -100:
                raise ValueError("PAC review token is outside the supervised target")
            review_mask[absolute_index] = True

    if not any(review_mask):
        raise ValueError("PAC review fields produced no supervised tokenizer positions")
    return review_mask


def validate_review_token_coverage(
    examples: list[tuple[str, str]],
    encoded_examples: list[tuple],
) -> dict[str, int]:
    """Fail if an explicit review decision is missing from supervised tokens."""
    if len(examples) != len(encoded_examples):
        raise ValueError("PAC review-token coverage inputs must have matching lengths")
    coverage: dict[str, int] = {}
    for (_, completion), encoded in zip(examples, encoded_examples):
        if len(encoded) != 7:
            raise ValueError("PAC review-token coverage requires seven-field encoded examples")
        payload = json.loads(completion)
        decision = payload.get("intent_decision", "NONE")
        if decision == "NONE":
            continue
        if decision not in INTENTION_REVIEW_DECISIONS:
            raise ValueError(f"unsupported intention review decision for token coverage: {decision!r}")
        review_mask = encoded[5]
        if len(review_mask) != len(encoded[1]):
            raise ValueError("PAC review-token mask must align with labels")
        positions = [index for index, marked in enumerate(review_mask) if marked]
        if not positions:
            raise ValueError(f"review fields for {decision} have no supervised tokenizer positions")
        if any(encoded[1][index] == -100 for index in positions):
            raise ValueError(f"review fields for {decision} include an unsupervised token")
        coverage[decision] = coverage.get(decision, 0) + len(positions)
    return coverage


def validate_action_token_coverage(
    examples: list[tuple[str, str]],
    encoded_examples: list[tuple],
) -> dict[str, int]:
    """Fail if any intention-text span is absent from its supervised example."""
    if len(examples) != len(encoded_examples):
        raise ValueError("PAC action-token coverage inputs must have matching lengths")
    expected_actions: set[str] = set()
    for _, completion in examples:
        payload = json.loads(completion)
        action = payload.get("action") if isinstance(payload, dict) else None
        if not is_valid_intent_text(action):
            raise ValueError(f"unsupported action target for token coverage: {action!r}")
        expected_actions.add(action)
    coverage = {action: 0 for action in expected_actions}
    for (_, completion), encoded in zip(examples, encoded_examples):
        if len(encoded) not in {4, 5, 6, 7}:
            raise ValueError("PAC encoded intention example must include its token mask and sample weight")
        input_ids, labels, action_mask, _ = encoded[:4]
        if len(input_ids) != len(labels) or len(action_mask) != len(labels):
            raise ValueError("PAC action-token mask must align with input IDs and labels")
        payload = json.loads(completion)
        action = payload.get("action") if isinstance(payload, dict) else None
        if not is_valid_intent_text(action):
            raise ValueError(f"unsupported action target for token coverage: {action!r}")
        positions = [index for index, marked in enumerate(action_mask) if marked]
        if not positions:
            raise ValueError(f"action field for {action} has no supervised tokenizer positions")
        if any(labels[index] == -100 for index in positions):
            raise ValueError(f"action field for {action} includes an unsupervised token")
        coverage[action] += 1
    if any(count == 0 for count in coverage.values()):
        missing = [action for action, count in coverage.items() if count == 0]
        raise ValueError(f"PAC action-token coverage missing action classes: {missing}")
    return coverage


def action_token_span_counts(
    examples: list[tuple[str, str]],
    encoded_examples: list[tuple],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for (_, completion), encoded in zip(examples, encoded_examples):
        mask = encoded[2]
        action = json.loads(completion)["action"]
        if not is_valid_intent_text(action):
            raise ValueError(f"invalid action label in token-span counts: {action!r}")
        counts[action] = counts.get(action, 0) + sum(mask)
    return counts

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
    torch.manual_seed(73)
    selected = examples if limit <= 0 else examples[: min(limit, len(examples))]
    valid_json = 0
    valid_schema = 0
    valid_review_schema = 0
    review_decisions_expected: list[str] = []
    review_decisions_predicted: list[str | None] = []
    nonempty_reply = 0
    valid_action = 0
    known_action = 0
    unmapped_intent = 0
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
        if "MODE=private-intention-review" in prompt:
            interaction_type = "internal_review"
        elif source_message.startswith("Speak to "):
            interaction_type = "initiative"
        elif _has_recent_conversation_context(prompt):
            interaction_type = "incoming_contextual"
        else:
            interaction_type = "incoming"
        bucket = interaction_counts.setdefault(interaction_type, {
            "examples": 0,
            "valid_json": 0,
            "valid_schema": 0,
            "valid_review_schema": 0,
            "spoken_replies": 0,
            "silence_replies": 0,
            "assistant_style_replies": 0,
            "expected_silences": 0,
            "correct_silences": 0,
            "predicted_silences": 0,
            "none_action_predictions": 0,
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
                do_sample=True,
                temperature=GENERATION_TEMPERATURE,
                top_p=GENERATION_TOP_P,
                top_k=GENERATION_TOP_K,
                repetition_penalty=GENERATION_REPETITION_PENALTY,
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
        review_schema_ok = False
        predicted_review_decision: str | None = None
        expected_payload = parse_structured_output(expected)
        expected_action = (
            expected_payload.get("action") if expected_payload is not None else None
        )
        expected_review_decision = (
            expected_payload.get("intent_decision", "NONE")
            if expected_payload is not None else "NONE"
        )
        review_decisions_expected.append(str(expected_review_decision))
        if not is_valid_intent_text(expected_action):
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
            if is_valid_intent_text(action):
                valid_action += 1
                predicted_action = normalize_intent_text(action)
                if normalize_intent_text(action) in EXECUTABLE_ACTIONS:
                    known_action += 1
                else:
                    unmapped_intent += 1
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
            review_schema_ok = is_valid_review_payload_schema(payload)
            decision_value = payload.get("intent_decision", "NONE")
            if isinstance(decision_value, str) and decision_value in INTENTION_REVIEW_DECISIONS:
                predicted_review_decision = decision_value
            if schema_ok:
                valid_schema += 1
                bucket["valid_schema"] += 1
            if review_schema_ok:
                valid_review_schema += 1
                bucket["valid_review_schema"] += 1

        if interaction_type in {"initiative", "internal_review"} and predicted_action == "NONE":
            bucket["none_action_predictions"] += 1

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
                "valid_review_schema": str(review_schema_ok).lower(),
                "expected_intent_decision": str(expected_review_decision),
                "predicted_intent_decision": predicted_review_decision or "INVALID_OR_MISSING",
            })
            sampled_groups[sample_group] = sampled_groups.get(sample_group, 0) + 1
        review_decisions_predicted.append(predicted_review_decision)

    denominator = float(len(selected)) if selected else 1.0
    interaction_quality: dict[str, dict[str, float | int]] = {}
    for interaction_type, counts in interaction_counts.items():
        count = max(1, counts["examples"])
        spoken = counts["spoken_replies"]
        interaction_quality[interaction_type] = {
            "examples": counts["examples"],
            "valid_json_rate": counts["valid_json"] / count,
            "valid_schema_rate": counts["valid_schema"] / count,
            "valid_review_schema_rate": counts["valid_review_schema"] / count,
            "nonempty_reply_rate": spoken / count,
            "silence_rate": counts["silence_replies"] / count,
            "expected_silence_examples": counts["expected_silences"],
            "none_action_rate": counts["none_action_predictions"] / count,
            "silence_precision": counts["correct_silences"] / max(1, counts["predicted_silences"]),
            "silence_recall": counts["correct_silences"] / max(1, counts["expected_silences"]),
            "assistant_style_reply_rate": counts["assistant_style_replies"] / max(1, spoken),
            "unique_reply_rate": len(set(interaction_replies.get(interaction_type, []))) / max(1, spoken),
        }

    return {
        "examples": len(selected),
        "valid_json_rate": valid_json / denominator,
        "valid_schema_rate": valid_schema / denominator,
        "valid_review_schema_rate": valid_review_schema / denominator,
        "review_decision_accuracy": (
            sum(expected == predicted for expected, predicted
                in zip(review_decisions_expected, review_decisions_predicted))
            / denominator
        ),
        "nonempty_reply_rate": nonempty_reply / denominator,
        "valid_action_rate": valid_action / denominator,
        "valid_intent_rate": valid_action / denominator,
        "known_action_rate": known_action / denominator,
        "unmapped_intent_rate": unmapped_intent / denominator,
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
    priority_token_mask: torch.Tensor | None = None,
    priority_token_weight: float | list[float] = 1.0,
    review_token_mask: torch.Tensor | None = None,
    review_token_weight: float | list[float] = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weight immediate action and long-term review fields with separate budgets."""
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

    def normalize_weights(value: float | list[float], field: str) -> list[float]:
        if isinstance(value, (int, float)):
            weights = [float(value)] * labels.shape[0]
        else:
            try:
                weights = [float(weight) for weight in value]
            except (TypeError, ValueError) as error:
                raise ValueError(f"{field} must be a number or a sequence of numbers") from error
            if len(weights) != labels.shape[0]:
                display_name = (
                    "priority-token weight" if field == "priority_token_weight"
                    else "review-token weight"
                )
                raise ValueError(
                    f"one {display_name} ({field}) is required per batched dialogue"
                )
        if any(not math.isfinite(weight) or weight < 1.0 for weight in weights):
            raise ValueError(f"{field} values must be finite and at least one")
        return weights

    priority_weights = normalize_weights(priority_token_weight, "priority_token_weight")
    review_weights = normalize_weights(review_token_weight, "review_token_weight")
    for mask, name in (
        (priority_token_mask, "priority"),
        (review_token_mask, "review"),
    ):
        if mask is not None:
            if mask.shape != labels.shape:
                raise ValueError(f"{name} token mask must align with PAC labels")
            if mask.dtype != torch.bool:
                raise ValueError(f"{name} token mask must use boolean values")
    if priority_token_mask is not None and review_token_mask is not None:
        if torch.any(priority_token_mask & review_token_mask):
            raise ValueError("action and review token masks must not overlap")

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    token_losses = F.cross_entropy(
        shift_logits.transpose(1, 2),
        shift_labels,
        ignore_index=-100,
        reduction="none",
    )
    supervised_mask = shift_labels.ne(-100)
    token_weights = supervised_mask.to(dtype=token_losses.dtype)

    def apply_priority_mask(
        mask: torch.Tensor | None,
        weights: list[float],
        name: str,
    ) -> None:
        nonlocal token_weights
        if mask is None or not any(weight > 1.0 for weight in weights):
            return
        selected = mask[:, 1:].to(device=labels.device, dtype=torch.bool)
        if torch.any(selected & ~supervised_mask):
            raise ValueError(f"{name} token mask marks a non-supervised target token")
        weight_tensor = torch.tensor(
            weights,
            dtype=token_losses.dtype,
            device=labels.device,
        ).unsqueeze(1)
        token_weights = torch.where(
            selected,
            weight_tensor.expand_as(token_weights),
            token_weights,
        )

    apply_priority_mask(priority_token_mask, priority_weights, "priority")
    apply_priority_mask(review_token_mask, review_weights, "review")

    per_example_losses = (
        token_losses * token_weights
    ).sum(dim=1) / token_weights.sum(dim=1).clamp_min(1.0)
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
        attn_implementation="sdpa",
    ).to("cpu")
    model.config.use_cache = False
    # CPU runners have limited memory. Recompute transformer activations during
    # backward instead of retaining every layer's 1k-token attention activations.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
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
    action_token_loss_weight = ACTION_TOKEN_LOSS_WEIGHT
    encoded_train = []
    for prompt, completion in train_examples:
        input_ids, labels = encode_dialogue(
            tokenizer, prompt, completion, max_sequence_length
        )
        action_mask = action_value_token_mask(
            tokenizer, completion, input_ids, labels
        )
        review_mask = review_value_token_mask(
            tokenizer, completion, input_ids, labels
        )
        sample_weight = dialogue_group_loss_weights[
            dialogue_training_group_key(prompt, completion)
        ]
        intention = json.loads(completion)["action"]
        priority_weight = intention_token_priority_weight(
            intention, sum(action_mask)
        )
        review_priority_weight = review_token_priority_weight(sum(review_mask))
        encoded_train.append((
            input_ids, labels, action_mask, sample_weight, priority_weight,
            review_mask, review_priority_weight
        ))
    action_token_coverage = validate_action_token_coverage(
        train_examples, encoded_train
    )
    action_token_span_coverage = action_token_span_counts(
        train_examples, encoded_train
    )
    review_token_coverage = validate_review_token_coverage(
        train_examples, encoded_train
    )
    priority_weight_values = [row[4] for row in encoded_train]
    review_priority_weight_values = [row[6] for row in encoded_train]
    open_intent_priority_weights = [
        row[4] for (_, completion), row in zip(train_examples, encoded_train)
        if intention_loss_class(json.loads(completion)["action"]) == "UNMAPPED_INTENT"
    ]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    accumulation = gradient_accumulation
    # Keep the physical CPU batch at one. Gradient accumulation preserves the
    # requested effective batch size without allocating attention tensors for
    # four long dialogue sequences simultaneously.
    micro_batch_size = min(CPU_MICRO_BATCH_SIZE, accumulation)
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
            priority_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            review_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            sample_weights: list[float] = []
            priority_weights: list[float] = []
            review_weights: list[float] = []
            for row_index, (
                input_values, label_values, action_values, action_weight,
                intention_priority_weight, review_values, review_priority_weight,
            ) in enumerate(examples):
                sequence_length = len(input_values)
                input_ids[row_index, :sequence_length] = torch.tensor(input_values, dtype=torch.long)
                labels[row_index, :sequence_length] = torch.tensor(label_values, dtype=torch.long)
                priority_token_mask[row_index, :sequence_length] = torch.tensor(
                    action_values, dtype=torch.bool
                )
                review_token_mask[row_index, :sequence_length] = torch.tensor(
                    review_values, dtype=torch.bool
                )
                attention_mask[row_index, :sequence_length] = 1
                sample_weights.append(action_weight)
                priority_weights.append(intention_priority_weight)
                review_weights.append(review_priority_weight)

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
                priority_token_mask=priority_token_mask,
                priority_token_weight=priority_weights,
                review_token_mask=review_token_mask,
                review_token_weight=review_weights,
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
            "equal total contribution per implemented motor-action class and the open "
            "UNMAPPED_INTENT class across dialogue modes; implemented motor-action tokens "
            "retain the legacy 8x weight, while open-vocabulary and NONE action text each use "
            "their own fixed extra-loss budget; explicit non-NONE review fields receive a "
            "separate fixed extra-loss budget independent of the immediate action"
        ),
        "action_token_loss_weight": action_token_loss_weight,
        "open_intent_extra_loss_budget": action_token_loss_weight - 1.0,
        "priority_token_weight_range": {
            "minimum": min(priority_weight_values, default=1.0),
            "maximum": max(priority_weight_values, default=1.0),
            "mean": sum(priority_weight_values) / max(1, len(priority_weight_values)),
        },
        "open_intent_priority_weight_range": {
            "minimum": min(open_intent_priority_weights, default=1.0),
            "maximum": max(open_intent_priority_weights, default=1.0),
            "mean": (
                sum(open_intent_priority_weights) / len(open_intent_priority_weights)
                if open_intent_priority_weights else 1.0
            ),
        },
        "action_priority_token_count": sum(action_token_span_coverage.values()),
        "action_token_target_coverage": action_token_coverage,
        "action_token_span_coverage": action_token_span_coverage,
        "review_token_coverage": review_token_coverage,
        "review_priority_token_weight_range": {
            "minimum": min(review_priority_weight_values, default=1.0),
            "maximum": max(review_priority_weight_values, default=1.0),
            "mean": sum(review_priority_weight_values) / max(1, len(review_priority_weight_values)),
        },
        "review_priority_token_count": sum(review_token_coverage.values()),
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

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .language import (
    BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, PACByteTokenizer,
    PACLanguageConfig, PACLanguageModel, LANGUAGE_SCHEMA_VERSION,
)


LANGUAGE_CHECKPOINT_VERSION = 1
MODEL_FAMILY = "PACLanguageModel"


def load_examples(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"PAC language seed corpus does not exist: {path}")
    examples: list[tuple[str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            prompt = row["prompt"]
            completion = row["completion"]
            if not isinstance(prompt, str) or not isinstance(completion, str):
                raise TypeError("prompt and completion must be strings")
            if not prompt.strip() or not completion.strip():
                raise ValueError("prompt and completion must not be empty")
            examples.append((prompt.strip(), completion.strip()))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid PAC language example at line {line_number}: {exc}") from exc
    if len(examples) < 8:
        raise ValueError("PAC language training requires at least eight independently authored examples")
    return examples


def encode_examples(examples: list[tuple[str, str]]) -> list[tuple[list[int], int]]:
    """Return token sequences and the first input position that predicts a reply byte."""
    sequences: list[tuple[list[int], int]] = []
    for prompt, completion in examples:
        tokens = [BOS_TOKEN]
        tokens.extend(PACByteTokenizer.encode(prompt))
        reply_start = len(tokens)
        tokens.extend(PACByteTokenizer.encode(completion))
        tokens.append(EOS_TOKEN)
        sequences.append((tokens, reply_start - 1))
    return sequences


class LanguageWindowDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self, sequences: list[tuple[list[int], int]], sequence_length: int
    ) -> None:
        if sequence_length < 32:
            raise ValueError("sequence_length must be >=32")
        self.sequence_length = sequence_length
        stride = max(16, sequence_length // 2)
        windows: list[tuple[list[int], list[int]]] = []
        for sequence, first_reply_input in sequences:
            if len(sequence) < 2:
                continue
            # A complete prompt/reply pair that fits in one recurrent window
            # must be trained as one uninterrupted sequence. Overlap is only
            # used for genuinely longer conversations, not to create a second
            # context-truncated copy of every short example.
            if len(sequence) <= sequence_length:
                starts = (0,)
            else:
                starts_list = list(range(0, len(sequence) - 1, stride))
                final_start = max(0, len(sequence) - sequence_length)
                if starts_list[-1] != final_start:
                    starts_list.append(final_start)
                starts = tuple(starts_list)
            for start in starts:
                source = sequence[start:start + sequence_length]
                original_targets = sequence[start + 1:start + sequence_length + 1]
                targets = [
                    token if start + local_index >= first_reply_input else PAD_TOKEN
                    for local_index, token in enumerate(original_targets)
                ]
                if len(source) < 8:
                    continue
                missing = sequence_length - len(source)
                source = source + [PAD_TOKEN] * missing
                targets = targets + [PAD_TOKEN] * (sequence_length - len(targets))
                if all(token == PAD_TOKEN for token in targets):
                    continue
                windows.append((source, targets))
        if not windows:
            raise ValueError("PAC language corpus did not produce any usable reply-training windows")
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        source, target = self.windows[index]
        return torch.tensor(source, dtype=torch.long), torch.tensor(target, dtype=torch.long)


def split_examples(
    examples: list[tuple[str, str]], validation_fraction: float, seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    validation_count = max(1, int(round(len(order) * validation_fraction)))
    validation_ids = set(order[:validation_count])
    training = [example for index, example in enumerate(examples) if index not in validation_ids]
    validation = [example for index, example in enumerate(examples) if index in validation_ids]
    if len(training) < 4:
        raise ValueError("not enough examples remain after the held-out validation split")
    return training, validation


def evaluate(model: PACLanguageModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            output = model(inputs)
            valid = targets.ne(PAD_TOKEN)
            count = int(valid.sum().item())
            if count == 0:
                continue
            loss = F.cross_entropy(
                output.logits.reshape(-1, model.config.vocab_size),
                targets.reshape(-1),
                ignore_index=PAD_TOKEN,
                reduction="sum",
            )
            weighted_loss += float(loss.item())
            token_count += count
    if token_count == 0:
        raise RuntimeError("held-out PAC language set contains no target tokens")
    return weighted_loss / token_count


def greedy_generate(
    model: PACLanguageModel,
    prompt: str,
    device: torch.device,
    maximum_bytes: int = 256,
) -> str:
    """Deterministic held-out generation used only for evaluation."""
    encoded = [BOS_TOKEN] + PACByteTokenizer.encode(prompt)
    encoded = encoded[-1536:]
    context = torch.tensor([encoded], dtype=torch.long, device=device)
    logits, state = model.prime(context)
    generated: list[int] = []
    for _ in range(maximum_bytes):
        scores = logits[0].clone()
        scores[PAD_TOKEN] = -torch.inf
        scores[BOS_TOKEN] = -torch.inf
        if scores.numel() != model.config.vocab_size:
            raise RuntimeError("PAC language evaluation received an invalid vocabulary dimension")
        token = int(torch.argmax(scores).item())
        if token == EOS_TOKEN:
            break
        if token < 0 or token > 255:
            break
        generated.append(token)
        next_token = torch.tensor([[token]], dtype=torch.long, device=device)
        output = model(next_token, state)
        logits, state = output.logits[:, -1, :], output.next_state
    return PACByteTokenizer.decode(generated).strip()


def evaluate_generation(
    model: PACLanguageModel,
    examples: list[tuple[str, str]],
    device: torch.device,
) -> dict[str, object]:
    """Measure structured conversational output on examples never trained on."""
    model.eval()
    selected = examples[: min(32, len(examples))]
    if not selected:
        return {
            "generation_examples": 0.0,
            "valid_json_rate": 0.0,
            "nonempty_reply_rate": 0.0,
            "valid_action_rate": 0.0,
        }
    valid_json = 0
    nonempty_reply = 0
    valid_action = 0
    samples: list[dict[str, str]] = []
    for prompt, reference in selected:
        generated = greedy_generate(model, prompt, device)
        message_line = next(
            (line.removeprefix("MESSAGE=") for line in prompt.splitlines()
             if line.startswith("MESSAGE=")),
            "",
        )
        expected_reply = ""
        try:
            expected_payload = json.loads(reference)
            expected_reply = str(expected_payload.get("reply", ""))
        except (json.JSONDecodeError, TypeError, AttributeError):
            pass
        try:
            payload = json.loads(generated)
        except (json.JSONDecodeError, TypeError):
            if len(samples) < 8:
                samples.append({
                    "message": message_line[:180],
                    "expected_reply": expected_reply[:180],
                    "generated": generated[:220],
                    "valid_json": "false",
                })
            continue
        if not isinstance(payload, dict):
            if len(samples) < 8:
                samples.append({
                    "message": message_line[:180],
                    "expected_reply": expected_reply[:180],
                    "generated": generated[:220],
                    "valid_json": "false",
                })
            continue
        valid_json += 1
        reply = payload.get("reply")
        if isinstance(reply, str) and reply.strip():
            nonempty_reply += 1
        if payload.get("action") in {
            "NONE", "FOLLOW_SPEAKER", "STOP", "COLLECT_VISIBLE_ITEM"
        }:
            valid_action += 1
        if len(samples) < 8:
            samples.append({
                "message": message_line[:180],
                "expected_reply": expected_reply[:180],
                "generated": str(reply or "")[:220],
                "valid_json": "true",
            })
    denominator = float(len(selected))
    return {
        "generation_examples": denominator,
        "valid_json_rate": valid_json / denominator,
        "nonempty_reply_rate": nonempty_reply / denominator,
        "valid_action_rate": valid_action / denominator,
        "sample_generations": samples,
    }


def train_language_model(
    dataset_path: Path,
    output_path: Path,
    *,
    epochs: int = 12,
    batch_size: int = 8,
    sequence_length: int = 256,
    hidden_size: int = 128,
    layers: int = 2,
    learning_rate: float = 0.001,
    seed: int = 37,
    device_name: str = "cpu",
    resume_path: Path | None = None,
) -> dict[str, object]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0.0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device(device_name)
    examples = load_examples(dataset_path)
    training_examples, validation_examples = split_examples(examples, 0.15, seed)
    training = LanguageWindowDataset(encode_examples(training_examples), sequence_length)
    validation = LanguageWindowDataset(encode_examples(validation_examples), sequence_length)
    train_loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False)

    config = PACLanguageConfig(hidden_size=hidden_size, layers=layers)
    model = PACLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-4)
    first_epoch = 0
    previous_best = math.inf
    if resume_path is not None:
        payload = torch.load(resume_path, map_location=device, weights_only=True)
        if payload.get("model_family") != MODEL_FAMILY:
            raise ValueError("resume checkpoint is not a PAC language checkpoint")
        if payload.get("language_schema_version") != LANGUAGE_SCHEMA_VERSION:
            raise ValueError("resume checkpoint has an incompatible language schema")
        saved_config = PACLanguageConfig(**payload["config"])
        if saved_config != config:
            raise ValueError("resume checkpoint architecture does not match requested configuration")
        model.load_state_dict(payload["state_dict"], strict=True)
        if "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        first_epoch = int(payload.get("epoch", 0))
        previous_best = float(payload.get("best_validation_loss", math.inf))

    history: list[dict[str, float]] = []
    best_validation = previous_best
    for epoch in range(first_epoch, first_epoch + epochs):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs)
            valid = targets.ne(PAD_TOKEN)
            count = int(valid.sum().item())
            if count == 0:
                continue
            loss = F.cross_entropy(
                output.logits.reshape(-1, config.vocab_size),
                targets.reshape(-1),
                ignore_index=PAD_TOKEN,
            )
            if not torch.isfinite(loss):
                raise RuntimeError("PAC language training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += float(loss.item()) * count
            epoch_tokens += count

        if epoch_tokens == 0:
            raise RuntimeError("PAC language training produced no valid target tokens")
        train_loss = epoch_loss / epoch_tokens
        validation_loss = evaluate(model, validation_loader, device)
        history.append({
            "epoch": float(epoch + 1),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        })
        best_validation = min(best_validation, validation_loss)

    generation_metrics = evaluate_generation(model, validation_examples, device)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    payload = {
        "model_family": MODEL_FAMILY,
        "language_checkpoint_version": LANGUAGE_CHECKPOINT_VERSION,
        "language_schema_version": LANGUAGE_SCHEMA_VERSION,
        "config": asdict(model_cpu.config),
        "state_dict": model_cpu.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": first_epoch + epochs,
        "best_validation_loss": best_validation,
        "training": {
            "examples": len(training_examples),
            "windows": len(training),
            "sequence_length": sequence_length,
            "epochs_this_run": epochs,
            "seed": seed,
            "history": history,
        },
        "validation": {
            "examples": len(validation_examples),
            "windows": len(validation),
            "last_loss": history[-1]["validation_loss"],
            "best_loss": best_validation,
            **generation_metrics,
        },
        "initialization": "random",
        "pretrained_weights": False,
        "tokenizer": "PAC UTF-8 byte vocabulary v1",
    }
    torch.save(payload, output_path)
    return {
        "checkpoint": str(output_path),
        "model_family": MODEL_FAMILY,
        "pretrained_weights": False,
        "training_examples": len(training_examples),
        "validation_examples": len(validation_examples),
        "training_windows": len(training),
        "validation_windows": len(validation),
        "final_train_loss": history[-1]["train_loss"],
        "final_validation_loss": history[-1]["validation_loss"],
        "best_validation_loss": best_validation,
        **generation_metrics,
        "epochs": first_epoch + epochs,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train PAC's own byte-level language model from scratch")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/language/seed_dialogues.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/pac_language_checkpoint.pt"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    result = train_language_model(
        args.dataset, args.output, epochs=args.epochs, batch_size=args.batch_size,
        sequence_length=args.sequence_length, hidden_size=args.hidden_size, layers=args.layers,
        learning_rate=args.learning_rate, seed=args.seed, device_name=args.device,
        resume_path=args.resume,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

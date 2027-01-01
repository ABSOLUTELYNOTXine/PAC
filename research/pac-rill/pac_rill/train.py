from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .codec import ByteCodec
from .model import PACRillConfig, PACRillLM, RillState
from .text_policy import validate_pac_ascii


class TrainingDocument(NamedTuple):
    tokens: Tensor
    loss_mask: Tensor


def _load_jsonl_document(line: str, source: Path, line_number: int) -> TrainingDocument:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
    messages = record.get("messages") if isinstance(record, dict) else None
    if not isinstance(messages, list):
        raise ValueError(f"{source}:{line_number}: expected an object with a messages array")
    try:
        for message_index, message in enumerate(messages):
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError(f"message {message_index} must contain string content")
            validate_pac_ascii(message["content"], f"{source}:{line_number} message {message_index}")
        values, mask = ByteCodec.encode_messages_with_mask(messages)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}:{line_number}: {exc}") from exc
    if not any(mask):
        raise ValueError(f"{source}:{line_number}: conversation has no assistant response targets")
    return TrainingDocument(
        torch.tensor(values, dtype=torch.long),
        torch.tensor(mask, dtype=torch.bool),
    )


def load_training_documents(root: Path) -> list[TrainingDocument]:
    if not root.exists():
        raise FileNotFoundError(f"Training data directory does not exist: {root}")
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".jsonl"}
    )
    if not paths:
        raise FileNotFoundError(
            f"No .txt or .jsonl training documents found under: {root}"
        )

    documents: list[TrainingDocument] = []
    for path in paths:
        if path.suffix.lower() == ".jsonl":
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if line.strip():
                    documents.append(_load_jsonl_document(line, path, line_number))
            continue

        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
        for paragraph_index, paragraph in enumerate(paragraphs):
            validate_pac_ascii(paragraph, f"{path} paragraph {paragraph_index + 1}")
            values = ByteCodec.encode_document(paragraph)
            documents.append(TrainingDocument(
                torch.tensor(values, dtype=torch.long),
                torch.ones(len(values), dtype=torch.bool),
            ))

    documents = [
        document for document in documents
        if document.tokens.numel() >= 3 and document.loss_mask.numel() == document.tokens.numel()
    ]
    unique_documents: list[TrainingDocument] = []
    seen_hashes: set[str] = set()
    duplicate_count = 0
    for document in documents:
        digest = hashlib.sha256()
        for value in document.tokens.tolist():
            digest.update(int(value).to_bytes(2, "little", signed=False))
        digest.update(bytes(document.loss_mask.tolist()))
        fingerprint = digest.hexdigest()
        if fingerprint in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(fingerprint)
        unique_documents.append(document)
    documents = unique_documents
    if duplicate_count:
        warnings.warn(f"Skipped {duplicate_count} exact duplicate training documents", RuntimeWarning)
    if len(documents) < 2:
        raise ValueError(
            "At least two independent documents are required for a document-level "
            "train/validation split. Use separate files, blank-line-separated text "
            "documents, or JSONL conversations."
        )
    return documents


def load_documents(root: Path) -> list[Tensor]:
    """Compatibility helper returning only encoded token sequences."""
    return [document.tokens for document in load_training_documents(root)]


def _document_parts(document: TrainingDocument | Tensor) -> tuple[Tensor, Tensor]:
    if isinstance(document, TrainingDocument):
        return document.tokens, document.loss_mask
    if isinstance(document, Tensor):
        return document, torch.ones_like(document, dtype=torch.bool)
    raise TypeError("documents must be TrainingDocument or Tensor instances")


def corpus_fingerprint(documents: list[TrainingDocument] | list[Tensor]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        tokens, loss_mask = _document_parts(document)
        digest.update(len(tokens).to_bytes(8, "little"))
        for value in tokens.tolist():
            digest.update(int(value).to_bytes(2, "little", signed=False))
        digest.update(bytes(loss_mask.tolist()))
        digest.update(b"\\0")
    return digest.hexdigest()


def split_fingerprint(
    train_docs: list[TrainingDocument] | list[Tensor],
    validation_docs: list[TrainingDocument] | list[Tensor],
) -> str:
    combined = hashlib.sha256()
    combined.update(corpus_fingerprint(train_docs).encode("ascii"))
    combined.update(corpus_fingerprint(validation_docs).encode("ascii"))
    return combined.hexdigest()

def split_documents(
    documents: list[TrainingDocument] | list[Tensor],
    validation_fraction: float,
    seed: int,
) -> tuple[list[TrainingDocument] | list[Tensor], list[TrainingDocument] | list[Tensor]]:
    if len(documents) < 2:
        raise ValueError("At least two documents are required")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randperm(len(documents), generator=generator).tolist()
    validation_count = max(1, int(round(len(documents) * validation_fraction)))
    validation_count = min(validation_count, len(documents) - 1)
    validation_indices = set(indices[:validation_count])
    train_docs = [doc for index, doc in enumerate(documents) if index not in validation_indices]
    validation_docs = [doc for index, doc in enumerate(documents) if index in validation_indices]
    return train_docs, validation_docs




def _state_to_cpu(state: RillState | None) -> list[Tensor] | None:
    if state is None:
        return None
    return [value.detach().cpu() for value in state]


def _state_from_checkpoint(values: list[Tensor] | None, device: torch.device) -> RillState | None:
    if values is None:
        return None
    if len(values) != 4:
        raise ValueError("Checkpoint contains an invalid recurrent state")
    return RillState(*(value.to(device) for value in values))


def atomic_torch_save(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def evaluate_documents(
    model: PACRillLM,
    documents: list[TrainingDocument] | list[Tensor],
    sequence_length: int,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for document in documents:
            tokens, loss_mask = _document_parts(document)
            state = model.initial_state(1, device=device)
            for offset in range(0, tokens.numel() - 1, sequence_length):
                end = min(offset + sequence_length, tokens.numel() - 1)
                inputs = tokens[offset:end].unsqueeze(0).to(device)
                targets = tokens[offset + 1:end + 1].unsqueeze(0).to(device)
                target_mask = loss_mask[offset + 1:end + 1].to(device)
                logits, state = model(inputs, state)
                if bool(target_mask.any()):
                    selected_logits = logits.reshape(-1, logits.shape[-1])[target_mask]
                    selected_targets = targets.reshape(-1)[target_mask]
                    total_loss += float(
                        F.cross_entropy(
                            selected_logits,
                            selected_targets,
                            reduction="sum",
                        ).item()
                    )
                    total_tokens += int(target_mask.sum().item())
                state = state.detach()
    model.train()
    if total_tokens == 0:
        raise ValueError("Validation split contains no supervised prediction targets")
    return total_loss / total_tokens

def make_model_checkpoint(
    model: PACRillLM,
    step: int,
    validation_loss: float,
    data_hash: str,
) -> dict[str, Any]:
    return {
        "format": "pac-rill-model-v2",
        "config": model.config_dict,
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "step": step,
        "parameter_count": model.parameter_count,
        "validation_loss": validation_loss,
        "data_fingerprint": data_hash,
    }


def make_training_checkpoint(
    model: PACRillLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    order: list[int],
    document_position: int,
    offset: int,
    state: RillState | None,
    shuffle_generator: torch.Generator,
    best_validation_loss: float,
    data_hash: str,
    split_hash: str,
    device_type: str,
    training_settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format": "pac-rill-train-v2",
        "config": model.config_dict,
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "order": order,
        "document_position": document_position,
        "offset": offset,
        "recurrent_state": _state_to_cpu(state),
        "shuffle_rng_state": shuffle_generator.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "best_validation_loss": best_validation_loss,
        "parameter_count": model.parameter_count,
        "data_fingerprint": data_hash,
        "split_fingerprint": split_hash,
        "device_type": device_type,
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "training_settings": training_settings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train PAC-Rill from random initialization or resume a saved run"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/pac-rill.pt"))
    parser.add_argument("--steps", type=int, default=3000, help="total optimizer updates, not additional updates")
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--aux-weight", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--microsteps", type=int, default=1)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    if args.steps < 1 or args.sequence_length < 1 or args.eval_every < 1:
        raise ValueError("steps, sequence-length and eval-every must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.aux_weight < 0:
        raise ValueError("learning-rate must be positive; other loss/decay values cannot be negative")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    documents = load_training_documents(args.data)
    data_hash = corpus_fingerprint(documents)
    train_docs, validation_docs = split_documents(
        documents, args.validation_fraction, args.seed
    )
    split_hash = split_fingerprint(train_docs, validation_docs)
    training_settings = {
        "sequence_length": args.sequence_length,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "aux_weight": args.aux_weight,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
    }

    config = PACRillConfig(
        d_model=args.width,
        memory_window=args.window,
        microsteps=args.microsteps,
    )
    model = PACRillLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    shuffle_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)

    step = 0
    epoch = 0
    order = torch.randperm(
        len(train_docs), generator=shuffle_generator
    ).tolist()
    document_position = 0
    offset = 0
    recurrent_state: RillState | None = None
    best_validation_loss = math.inf
    last_path = args.out.with_name(args.out.stem + ".last.pt")

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "pac-rill-train-v2":
            raise ValueError("Resume file is not a PAC-Rill training checkpoint v2")
        if checkpoint.get("data_fingerprint") != data_hash:
            raise ValueError("Training data differs from the checkpoint; refusing an unsafe resume")
        if checkpoint.get("split_fingerprint") != split_hash:
            raise ValueError("Train/validation split differs from the checkpoint; refusing an unsafe resume")
        if checkpoint.get("training_settings") != training_settings:
            raise ValueError("Training settings differ from the checkpoint; refusing a non-reproducible resume")
        if checkpoint.get("device_type") != device.type:
            raise ValueError("Training device type differs from the checkpoint; exact resume is not guaranteed")
        if checkpoint.get("config") != model.config_dict:
            raise ValueError("Model configuration differs from the checkpoint")
        if not args.out.exists():
            raise FileNotFoundError("Best inference checkpoint is missing; restore it before resuming this training run")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        step = int(checkpoint["step"])
        epoch = int(checkpoint["epoch"])
        order = [int(value) for value in checkpoint["order"]]
        document_position = int(checkpoint["document_position"])
        offset = int(checkpoint["offset"])
        recurrent_state = _state_from_checkpoint(checkpoint["recurrent_state"], device)
        shuffle_generator.set_state(checkpoint["shuffle_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda":
            cuda_rng_state = checkpoint.get("cuda_rng_state")
            if not isinstance(cuda_rng_state, list):
                raise ValueError("Checkpoint does not contain CUDA RNG state")
            torch.cuda.set_rng_state_all(cuda_rng_state)
        best_validation_loss = float(checkpoint["best_validation_loss"])
        if args.steps <= step:
            raise ValueError(f"--steps ({args.steps}) must exceed the saved step ({step})")
        if sorted(order) != list(range(len(train_docs))):
            raise ValueError("Checkpoint document order is invalid")
        if not 0 <= document_position <= len(order):
            raise ValueError("Checkpoint document position is invalid")

    model.train()
    print(
        f"device={device} documents={len(documents)} train_documents={len(train_docs)} "
        f"validation_documents={len(validation_docs)} params={model.parameter_count}"
    )
    print(
        f"fp32_parameter_bytes={model.parameter_count * 4} "
        f"state_bytes_per_subject={3 * config.d_model * 4 + config.memory_window * config.d_model * 4}"
    )

    while step < args.steps:
        if document_position >= len(order):
            epoch += 1
            order = torch.randperm(
                len(train_docs), generator=shuffle_generator
            ).tolist()
            document_position = 0
            offset = 0
            recurrent_state = None

        document = train_docs[order[document_position]]
        document_tokens, document_mask = _document_parts(document)
        if offset >= document_tokens.numel() - 1:
            document_position += 1
            offset = 0
            recurrent_state = None
            continue

        end = min(offset + args.sequence_length, document_tokens.numel() - 1)
        inputs = document_tokens[offset:end].unsqueeze(0).to(device)
        targets = document_tokens[offset + 1:end + 1].unsqueeze(0).to(device)
        target_mask = document_mask[offset + 1:end + 1].to(device)
        input_mask = document_mask[offset:end].to(device)
        has_targets = bool(target_mask.any())

        if has_targets:
            optimizer.zero_grad(set_to_none=True)
            logits, next_state, auxiliary = model(
                inputs, recurrent_state, return_aux=True
            )
        else:
            with torch.no_grad():
                _, next_state = model(inputs, recurrent_state)
            logits = None
            auxiliary = None

        offset = end
        recurrent_state = next_state.detach()
        if offset >= document_tokens.numel() - 1:
            document_position += 1
            offset = 0
            recurrent_state = None

        if not has_targets:
            continue
        if logits is None or auxiliary is None:
            raise RuntimeError("Supervised training chunk did not produce loss tensors")

        flat_mask = target_mask.reshape(-1)
        selected_logits = logits.reshape(-1, logits.shape[-1])[flat_mask]
        selected_targets = targets.reshape(-1)[flat_mask]
        language_loss = F.cross_entropy(selected_logits, selected_targets)
        if bool(input_mask.any()):
            prediction_loss = auxiliary.reshape(-1)[input_mask.reshape(-1)].mean()
        else:
            prediction_loss = auxiliary.sum() * 0.0
        loss = language_loss + args.aux_weight * prediction_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss at step {step + 1}; last checkpoint: {last_path}"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )
        optimizer.step()
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            validation_loss = evaluate_documents(
                model, validation_docs, args.sequence_length, device
            )
            print(
                f"step={step}/{args.steps} epoch={epoch} "
                f"train_ce={language_loss.item():.4f} "
                f"aux={prediction_loss.item():.4f} "
                f"validation_ce={validation_loss:.4f}"
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                atomic_torch_save(
                    make_model_checkpoint(
                        model, step, validation_loss, data_hash
                    ),
                    args.out,
                )
            atomic_torch_save(
                make_training_checkpoint(
                    model,
                    optimizer,
                    step,
                    epoch,
                    order,
                    document_position,
                    offset,
                    recurrent_state,
                    shuffle_generator,
                    best_validation_loss,
                    data_hash,
                    split_hash,
                    device.type,
                    training_settings,
                ),
                last_path,
            )

    if step == 0:
        raise RuntimeError("No optimizer updates were performed")
    if not args.out.exists():
        validation_loss = evaluate_documents(
            model, validation_docs, args.sequence_length, device
        )
        atomic_torch_save(
            make_model_checkpoint(model, step, validation_loss, data_hash),
            args.out,
        )
    print(f"best_validation_loss={best_validation_loss:.4f}")
    print(f"model_checkpoint={args.out.resolve()}")
    print(f"resume_checkpoint={last_path.resolve()}")


if __name__ == "__main__":
    main()

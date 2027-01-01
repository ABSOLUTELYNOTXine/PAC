from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch import nn

from .codec import BOS_ID
from .model import PACRillConfig, PACRillLM


def load_corpus(root: Path) -> torch.Tensor:
    files = sorted(path for path in root.rglob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No .txt training files found under: {root}")
    values: list[int] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if text.strip():
            values.append(BOS_ID)
            values.extend(text.encode("utf-8"))
            values.append(10)
    if len(values) < 4:
        raise ValueError("Training corpus is empty or too short")
    return torch.tensor(values, dtype=torch.long)


def sample_batch(
    data: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = data.numel() - sequence_length - 1
    if max_start < 1:
        raise ValueError(
            f"Corpus split has {data.numel()} bytes; need at least {sequence_length + 2}"
        )
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[start : start + sequence_length] for start in starts])
    y = torch.stack([data[start + 1 : start + sequence_length + 1] for start in starts])
    return x.to(device), y.to(device)


def evaluate(
    model: PACRillLM,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    batches: int = 8,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for split in (train_data, val_data):
            values: list[float] = []
            for _ in range(batches):
                x, y = sample_batch(split, batch_size, sequence_length, device)
                logits, _ = model(x)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
                )
                values.append(float(loss.item()))
            losses.append(sum(values) / len(values))
    model.train()
    return losses[0], losses[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PAC-Rill from random initialization")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/pac-rill.pt"))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--microsteps", type=int, default=2)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 1:
        raise ValueError("steps, batch-size and sequence-length must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    corpus = load_corpus(args.data)
    split_at = int(corpus.numel() * 0.95)
    train_data = corpus[:split_at]
    val_data = corpus[split_at:]
    required = args.sequence_length + 2
    if train_data.numel() < required or val_data.numel() < required:
        raise ValueError(
            f"Need at least {required} bytes in both train and validation splits; "
            f"got {train_data.numel()} and {val_data.numel()}. Add more text or lower sequence-length."
        )

    config = PACRillConfig(
        d_model=args.width,
        memory_window=args.window,
        microsteps=args.microsteps,
    )
    model = PACRillLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val = math.inf

    print(f"device={device} corpus_bytes={corpus.numel()} params={model.parameter_count}")
    print(f"fp32_parameter_bytes={model.parameter_count * 4}")

    for step in range(1, args.steps + 1):
        x, y = sample_batch(train_data, args.batch_size, args.sequence_length, device)
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            train_loss, val_loss = evaluate(
                model,
                train_data,
                val_data,
                args.batch_size,
                args.sequence_length,
                device,
            )
            print(
                f"step={step}/{args.steps} train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f}"
            )
            checkpoint = {
                "format": "pac-rill-v1",
                "config": model.config_dict,
                "model_state": model.state_dict(),
                "step": step,
                "parameter_count": model.parameter_count,
                "corpus_bytes": corpus.numel(),
            }
            torch.save(checkpoint, args.out.with_name(args.out.stem + ".last.pt"))
            if val_loss < best_val:
                best_val = val_loss
                torch.save(checkpoint, args.out)

    print(f"best_validation_loss={best_val:.4f}")
    print(f"checkpoint={args.out.resolve()}")


if __name__ == "__main__":
    main()

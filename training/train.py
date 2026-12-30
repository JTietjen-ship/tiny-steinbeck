"""Training loop for Tiny Steinbeck.

Usage (from repo root):
    /path/to/venv/bin/python training/train.py

This script expects a pre-tokenized 1D tensor at data/processed_data/train.pt.
If it is missing or empty, it will try to build it from data/steinbeck_texts/*.txt
using tokenizer/tokenizer.json.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

import torch

# Allow imports when running as `python training/train.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.config import ModelConfig, TrainConfig
from model.transformer import TinySteinbeck


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested in {"cuda", "mps"}:
        print(f"Requested device '{requested}' not available; falling back to CPU.")
    return torch.device("cpu")


def load_or_build_data(cfg: TrainConfig) -> torch.Tensor:
    data_path = REPO_ROOT / cfg.data_path
    if data_path.exists():
        data = torch.load(data_path)
        if isinstance(data, torch.Tensor) and data.numel() > 0:
            return data.long().flatten()
        print(f"Found {data_path} but it was empty/invalid; rebuilding...")

    # Build token dataset from raw text files.
    try:
        from tokenizers import Tokenizer
    except Exception as e:
        raise RuntimeError(
            "Training data is missing and tokenizers package is unavailable to rebuild it."
        ) from e

    tokenizer_path = REPO_ROOT / cfg.tokenizer_path
    corpus_dir = REPO_ROOT / cfg.corpus_dir
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    files = sorted(corpus_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No corpus .txt files found in {corpus_dir}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <|endoftext|> token")

    ids: list[int] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        # Encode as a single document to preserve intra-file structure.
        encoded = tokenizer.encode(text).ids
        if encoded:
            ids.extend(encoded)
            ids.append(eos_id)

    if not ids:
        raise RuntimeError("Corpus produced zero tokens. Check the input text files.")

    data = torch.tensor(ids, dtype=torch.long)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, data_path)
    print(f"Built dataset with {len(data):,} tokens -> {data_path}")
    return data


def split_data(data: torch.Tensor, val_fraction: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(data)
    if n < 2:
        raise ValueError("Dataset is too small to split.")
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val
    if n_train < 2:
        n_train, n_val = n - 1, 1
    return data[:n_train], data[n_train:]


def get_batch(split: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    # We need block_size+1 tokens to form x/y pairs.
    max_start = len(split) - (block_size + 1)
    if max_start < 0:
        raise ValueError(
            f"Dataset split too small ({len(split)} tokens) for block_size={block_size}. "
            "Reduce block_size or add more data."
        )
    ix = torch.randint(0, max_start + 1, (batch_size,)) # picks rand. start indices (batch_size many of them)
    x = torch.stack([split[i : i + block_size] for i in ix])
    y = torch.stack([split[i + 1 : i + block_size + 1] for i in ix]) # next pos. hence +1
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: TinySteinbeck,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for name, split in ("train", train_data), ("val", val_data):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(split, cfg.block_size, cfg.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(
    path: Path,
    model: TinySteinbeck,
    optimizer: torch.optim.Optimizer,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    step: int,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_cfg.__dict__,
            "train_config": train_cfg.__dict__,
            "step": step,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Tiny Steinbeck")
    p.add_argument("--data-path", default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-iters", type=int, default=None)
    p.add_argument("--device", default=None, help="cpu|cuda|mps")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--ckpt-name", default=None)
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_cfg = TrainConfig()
    model_cfg = ModelConfig()

    # CLI overrides
    for field in [
        "data_path",
        "block_size",
        "batch_size",
        "lr",
        "max_steps",
        "eval_interval",
        "eval_iters",
        "device",
        "out_dir",
        "ckpt_name",
    ]:
        val = getattr(args, field)
        if val is not None:
            setattr(train_cfg, field, val)

    # Keep model context window aligned with training block size.
    model_cfg.max_len = train_cfg.block_size

    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)
    print(f"Using device: {device}")

    data = load_or_build_data(train_cfg)
    print(f"Total tokens: {len(data):,}")

    train_data, val_data = split_data(data, val_fraction=0.1)
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    # Infer vocab size from data if it exceeds configured size.
    observed_vocab = int(data.max().item()) + 1
    if observed_vocab > model_cfg.vocab_size:
        print(
            f"Observed token id {observed_vocab - 1} exceeds configured vocab_size "
            f"{model_cfg.vocab_size}; expanding vocab_size to {observed_vocab}."
        )
        model_cfg.vocab_size = observed_vocab

    model = TinySteinbeck(
        vocab_size=model_cfg.vocab_size,
        d_model=model_cfg.d_model,
        max_len=model_cfg.max_len,
        dropout=model_cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    start_step = 0
    best_val_loss = float("inf")
    ckpt_path = REPO_ROOT / train_cfg.out_dir / train_cfg.ckpt_name

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = REPO_ROOT / resume_path
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from {resume_path} at step {start_step} (best val {best_val_loss:.4f})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    print(
        f"Training for {train_cfg.max_steps} steps "
        f"(block_size={train_cfg.block_size}, batch_size={train_cfg.batch_size}, lr={train_cfg.lr})"
    )

    model.train()
    for step in range(start_step, train_cfg.max_steps):
        # Periodic evaluation + checkpointing.
        # if time for checkpoint or is last step
        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps - 1:
            losses = estimate_loss(model, train_data, val_data, train_cfg, device)
            train_ppl = math.exp(min(losses["train"], 20))
            val_ppl = math.exp(min(losses["val"], 20))
            print(
                f"step {step:4d} | train loss {losses['train']:.4f} (ppl {train_ppl:.2f}) "
                f"| val loss {losses['val']:.4f} (ppl {val_ppl:.2f})"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(
                    ckpt_path, model, optimizer, model_cfg, train_cfg, step, best_val_loss
                )
                print(f"  saved checkpoint: {ckpt_path}")

        x, y = get_batch(train_data, train_cfg.block_size, train_cfg.batch_size, device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True) # reset gradients
        loss.backward() # backwards pass
        if train_cfg.grad_clip and train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

    # Final eval/save in case max_steps % eval_interval != 0.
    losses = estimate_loss(model, train_data, val_data, train_cfg, device)
    if losses["val"] < best_val_loss:
        best_val_loss = losses["val"]
        save_checkpoint(
            ckpt_path, model, optimizer, model_cfg, train_cfg, train_cfg.max_steps - 1, best_val_loss
        )
        print(f"Saved final checkpoint: {ckpt_path}")

    print("Training complete.")
    print(
        f"Final: train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | best val {best_val_loss:.4f}"
    )


if __name__ == "__main__":
    main()

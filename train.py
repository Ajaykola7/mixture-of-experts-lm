"""Train one model on TinyStories.

    python3 train.py --variant moe-top2

Every variant sees the same tokens in the same order and has the same attention layers; only the feed-forward part
differs. The first run also trains the tokenizer and tokenises the data (about a minute).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch

from moe import data
from moe.model import GPT, Config, save

ROOT = pathlib.Path(__file__).resolve().parent
VARIANTS = {
    "dense": {},                                                          # 5.8M parameters, all used for every token
    "dense-wide": {"hidden": 1376},                                       # as much work per token as two of eight experts
    "moe-top1": {"experts": 8, "top_k": 1},                               # 28M parameters, 5.8M used per token
    "moe-top2": {"experts": 8, "top_k": 2},                               # 28M parameters, 9.0M used per token
    "moe-top2-unbalanced": {"experts": 8, "top_k": 2, "balance": 0.0, "z_loss": 0.0},
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def learning_rate(step, steps, peak, warmup=200):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


@torch.no_grad()
def validation_loss(model, valid, batches, context, device):
    model.eval()
    losses = []
    for k in range(batches):
        rows = torch.from_numpy(np.stack([valid[s:s + context + 1].astype(np.int64) for s in range(k * 16 * context, (k + 1) * 16 * context, context)]))
        losses.append(model(rows[:, :-1].to(device), rows[:, 1:].to(device))[1]["cross_entropy"].item())
    model.train()
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, default="moe-top2")
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    arguments = parser.parse_args()
    device = pick_device()
    tokenizer, folder = data.prepare(arguments.data)
    train, valid = data.tokens(folder, "train"), data.tokens(folder, "valid")
    torch.manual_seed(0)
    model = GPT(Config(vocab=tokenizer.size, **VARIANTS[arguments.variant])).to(device)
    total, active = model.counts()
    print(f"{arguments.variant}: {total / 1e6:.2f}M parameters, {active / 1e6:.2f}M used per token, {len(train) / 1e6:.0f}M training tokens", flush=True)
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimiser = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.1}, {"params": others, "weight_decay": 0.0}], arguments.lr, betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(0)
    context, history, begin, seen = model.config.context, [], time.time(), 0
    for step in range(arguments.steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, arguments.steps, arguments.lr)
        x, y = data.batch(train, arguments.batch, context, generator, device)
        _, losses, stats = model(x, y)
        optimiser.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        seen += x.numel()
        if (step + 1) % 250 == 0 or step + 1 == arguments.steps:
            row = {"step": step + 1, "tokens": seen, "train": losses["cross_entropy"].item(), "minutes": (time.time() - begin) / 60}
            if not math.isfinite(row["train"]):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            if model.config.experts:
                load = torch.stack([s["load"] for s in stats]).cpu()
                row["busiest_expert"] = float(load.max(1).values.mean() * model.config.experts)    # 1 when even
            if (step + 1) % 1000 == 0 or step + 1 == arguments.steps:
                row["valid"] = validation_loss(model, valid, 25, context, device)
            history.append(row)
            print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    for folder_name in ("weights", "results"):
        (ROOT / folder_name).mkdir(exist_ok=True)
    save(model, ROOT / f"weights/{arguments.variant}.pt", variant=arguments.variant, steps=arguments.steps,
         tokens_per_second=seen / (time.time() - begin) / 1, parameters=total, active=active)
    (ROOT / f"results/training_{arguments.variant}.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()

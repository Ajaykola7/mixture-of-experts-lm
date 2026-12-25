"""Score every trained model on the validation stories and look inside the routers.

    python3 evaluate.py

Writes results/evaluation.json: validation loss, speed, how evenly tokens spread over the experts, how much the
choice of expert depends on the word itself, which words each expert takes, and one sample story per model.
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
from moe.model import load
from train import VARIANTS, pick_device

ROOT = pathlib.Path(__file__).resolve().parent
WINDOWS = 1500                    # validation windows of 256 tokens: 384k tokens


@torch.no_grad()
def score(model, valid, device):
    """Mean cross-entropy over the validation windows, and for a mixture every (token, layer, chosen experts)."""
    context, losses, routes, words = model.config.context, [], [], []
    for start in range(0, WINDOWS, 50):
        rows = torch.from_numpy(np.stack([valid[s * context:s * context + context + 1].astype(np.int64) for s in range(start, start + 50)])).to(device)
        _, out, stats = model(rows[:, :-1], rows[:, 1:])
        losses.append(out["cross_entropy"].item())
        if model.config.experts:
            routes.append(torch.stack([s["chosen"].cpu() for s in stats], 1))     # (tokens, layers, k)
            words.append(rows[:, :-1].reshape(-1).cpu())
    out = {"loss": float(np.mean(losses))}
    if routes:
        out["routes"], out["words"] = torch.cat(routes).numpy(), torch.cat(words).numpy()
    return out


def routing(routes, words, experts, tokenizer, layer, top=6, least=300):
    """Load per layer, and for one layer how much the word decides the expert, and each expert's favourite words."""
    layers = routes.shape[1]
    load = np.stack([np.bincount(routes[:, i].ravel(), minlength=experts) / routes[:, i].size for i in range(layers)])
    first = routes[:, layer, 0]                                               # each token's first choice
    joint = np.zeros((tokenizer.size, experts))
    np.add.at(joint, (words, first), 1)
    p = joint / joint.sum()
    pw, pe = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        information = np.nansum(p * np.log(p / (pw * pe)))
    entropy = -np.sum(pe * np.log(pe + 1e-12))
    common = joint.sum(1) >= least
    share = joint / np.maximum(joint.sum(1, keepdims=True), 1)
    favourites = []
    for e in range(experts):
        lift = np.where(common, share[:, e] / max(pe[0, e], 1e-9), 0)
        best = np.argsort(-lift)[:top]
        favourites.append([{"word": tokenizer.decode([int(w)]), "share": float(share[w, e])} for w in best])
    return {"load": load.tolist(), "word_decides": float(information / entropy), "favourites": favourites, "layer": layer}


@torch.no_grad()
def speed(model, device, batch=64, repeats=10):
    x = torch.randint(0, model.config.vocab, (batch, model.config.context), device=device)
    model(x)
    if device == "mps":
        torch.mps.synchronize()
    begin = time.time()
    for _ in range(repeats):
        model(x)
    if device == "mps":
        torch.mps.synchronize()
    return batch * model.config.context * repeats / (time.time() - begin)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    device = pick_device()
    tokenizer, folder = data.prepare(parser.parse_args().data)
    valid = data.tokens(folder, "valid")
    results = {}
    for name in VARIANTS:
        path = ROOT / f"weights/{name}.pt"
        if not path.exists():
            continue
        model, stored = load(path, device)
        found = score(model, valid, device)
        row = {"parameters": stored["parameters"], "active": stored["active"], "loss": found["loss"], "perplexity": math.exp(found["loss"]),
               "training_tokens_per_second": stored["tokens_per_second"], "inference_tokens_per_second": speed(model, device)}
        if model.config.experts:
            row["routing"] = routing(found["routes"], found["words"], model.config.experts, tokenizer, model.config.layers // 2)
        start = torch.tensor([tokenizer.encode("Once upon a time")], device=device)
        story = model.generate(start, 160, generator=torch.Generator(device).manual_seed(0) if device != "mps" else None, end=tokenizer.end)
        row["sample"] = tokenizer.decode(story[0].tolist()).split("<|endoftext|>")[0]
        results[name] = row
        print(f"{name}: loss {row['loss']:.4f} (perplexity {row['perplexity']:.2f}), {row['inference_tokens_per_second'] / 1e3:.0f}k tokens/s"
              + (f", word decides {row['routing']['word_decides']:.2f} of the choice" if "routing" in row else ""), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

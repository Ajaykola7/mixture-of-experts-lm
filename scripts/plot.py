"""The figure in the README, from results/evaluation.json and the training logs.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = {"dense": ("Dense", "#5f6368"), "dense-wide": ("Dense, feed-forward\ntwice as wide", "#9aa0a6"), "moe-top1": ("8 experts,\n1 per token", "#8ab4f8"),
         "moe-top2": ("8 experts,\n2 per token", "#1a73e8"), "moe-top2-unbalanced": ("8 experts, 2 per token,\nno balancing", "#d93025")}


def heatmap(axis, load, title):
    """load: (layers, experts) shares of the routed tokens; shown against an even share."""
    load = np.asarray(load)
    relative = load * load.shape[1]
    picture = axis.imshow(relative, cmap="RdBu_r", vmin=0, vmax=2, aspect="auto")
    for (i, j), value in np.ndenumerate(relative):
        axis.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8, color="white" if abs(value - 1) > 0.6 else "black")
    axis.set_xticks(range(load.shape[1]))
    axis.set_xticklabels(range(1, load.shape[1] + 1))
    axis.set_yticks(range(load.shape[0]))
    axis.set_yticklabels(range(1, load.shape[0] + 1))
    axis.set_xlabel("expert")
    axis.set_ylabel("layer")
    axis.set_title(title, fontsize=11)
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not (arguments.results / "evaluation.json").exists():
        raise SystemExit(f"{arguments.results / 'evaluation.json'} is missing: run `python3 evaluate.py` first")
    results = json.loads((arguments.results / "evaluation.json").read_text())
    names = [n for n in NAMES if n in results]
    if not names:
        raise SystemExit("results/evaluation.json holds none of the models: train one and run `python3 evaluate.py` first")
    figure, ((curves, bars), (even, uneven)) = plt.subplots(2, 2, figsize=(14, 9.6), constrained_layout=True)
    for name in names:
        log = arguments.results / f"training_{name}.json"
        if not log.exists():
            continue
        history = json.loads(log.read_text())
        label, colour = NAMES[name]
        curves.plot([r["step"] for r in history], [r["train"] for r in history], "-", color=colour, lw=1, alpha=0.35)
        checked = [r for r in history if "valid" in r]
        curves.plot([r["step"] for r in checked], [r["valid"] for r in checked], "o-", color=colour, lw=2, ms=5, label=label.replace("\n", " "))
    lowest = min(results[n]["loss"] for n in names)
    curves.set_ylim(lowest - 0.08, lowest + 0.9)
    curves.set_xlabel("training step (64 windows of 256 tokens each)")
    curves.set_ylabel("loss per token (thin: training batch, dots: validation)")
    curves.set_title("Learning")
    curves.legend(frameon=False, fontsize=8.5)
    full = names
    y = np.arange(len(full))
    values = [results[n]["loss"] for n in full]
    bars.hlines(y, min(values) - 0.05, values, color="#dadce0", lw=1)                # a dot, not a bar: the axis does not start at zero
    bars.scatter(values, y, s=90, color=[NAMES[n][1] for n in full], zorder=3)
    for i, n in enumerate(full):
        row = results[n]
        bars.text(values[i], i, f"  {values[i]:.3f}\n  {row['active'] / 1e6:.1f}M of {row['parameters'] / 1e6:.1f}M used per token\n  {row['inference_tokens_per_second'] / 1e3:.0f}k tokens a second through the model",
                  va="center", fontsize=8.5)
    bars.set_yticks(y)
    bars.set_yticklabels([NAMES[n][0] for n in full], fontsize=9)
    bars.set_xlim(min(values) - 0.05, max(values) + 0.7 * max(0.05, max(values) - min(values)) + 0.05)
    bars.set_ylim(len(full) - 0.5, -0.5)
    bars.set_xlabel("validation loss per token (lower is better)")
    bars.set_title("After the same number of steps")
    for axis in (curves, bars):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    picture = None                                     # the two lower panels need the models with experts; without them they stay empty
    for axis, name, title in ((even, "moe-top2", "Share of tokens per expert, with the balancing losses"), (uneven, "moe-top2-unbalanced", "Without them")):
        if name in results:
            picture = heatmap(axis, results[name]["routing"]["load"], title)
        else:
            axis.axis("off")
    if picture is not None:
        figure.colorbar(picture, ax=[even, uneven], fraction=0.03, pad=0.02, label="times an even share")
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=115, metadata={"Software": None})


if __name__ == "__main__":
    main()

"""Render the fixed-seed gameplay comparison report without loading a model."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


_TILES = (512, 1024, 2048)
_LABELS = {
    "official": "Official",
    "lr8e-5-kl003": "Head LR 8e-5 / KL .03",
    "lr8e-5-kl015": "Head LR 8e-5 / KL .15",
    "head8000-kl015": "8k head / KL .15",
}
_COLORS = ("#2876a8", "#cf6437", "#5b8c5a", "#8b6cae", "#9b6b43")


def _label(name: str) -> str:
    return _LABELS.get(name, name.replace("_", " "))


def _episodes(results, name):
    value = results.get(name, []) if isinstance(results, dict) else []
    if isinstance(value, dict):
        value = value.get("episodes", value.get("results", []))
    if not isinstance(value, list):
        raise ValueError(f"results for arm {name!r} must be a list")
    return value


def _rate_and_interval(aggregate, tile):
    thresholds = aggregate.get("thresholds", {})
    item = thresholds.get(str(tile), thresholds.get(tile))
    if item is None:
        rate = float(aggregate.get("tile_rates", {}).get(tile, aggregate.get(f"{tile}_rate", 0.0)))
        return rate, rate, rate
    rate = float(item.get("rate", 0.0))
    return rate, float(item.get("lower", rate)), float(item.get("upper", rate))


def plot(run: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report_path = run / "result.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report.get("summary")
    if not isinstance(summary, dict) or not isinstance(summary.get("arms"), dict) or not summary["arms"]:
        raise ValueError("result.json must contain summary.arms")
    arms = summary["arms"]
    results = report.get("results", {})
    names = list(arms)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6.8), layout="constrained")
    left, right = axes
    centers = list(range(len(_TILES)))
    width = 0.78 / max(1, len(names))
    for arm_index, name in enumerate(names):
        values, lower_errors, upper_errors = [], [], []
        for tile in _TILES:
            rate, lower, upper = _rate_and_interval(arms[name], tile)
            values.append(rate * 100.0)
            lower_errors.append(max(0.0, (rate - lower) * 100.0))
            upper_errors.append(max(0.0, (upper - rate) * 100.0))
        offsets = [center - 0.39 + width / 2 + arm_index * width for center in centers]
        left.bar(offsets, values, width=width, label=_label(str(name)),
                 color=_COLORS[arm_index % len(_COLORS)], alpha=.9,
                 yerr=[lower_errors, upper_errors], capsize=3, error_kw={"elinewidth": 1})
    left.set_xticks(centers, [str(tile) for tile in _TILES])
    left.set_ylim(0, 100)
    left.set_ylabel("Reached games (%)")
    left.set_xlabel("Largest tile")
    left.set_title("Reach rates (Wilson 95% intervals)")
    left.grid(axis="y", alpha=.2)
    left.legend(frameon=False, fontsize=9)

    for arm_index, name in enumerate(names):
        episodes = _episodes(results, name)
        scores = sorted(float(row["score"]) for row in episodes if "score" in row)
        if not scores:
            continue
        ys = [(index + 1) / len(scores) for index in range(len(scores))]
        right.step(scores, ys, where="post", label=_label(str(name)),
                   color=_COLORS[arm_index % len(_COLORS)], linewidth=2)
    right.set_xlim(left=0)
    right.set_ylim(0, 1)
    right.set_xlabel("Final score")
    right.set_ylabel("Fraction of games ≤ score")
    right.set_title("Stopped-score ECDF")
    right.grid(alpha=.2)
    right.legend(frameon=False, fontsize=9)

    n_values = [arms[name].get("n", arms[name].get("episodes", 0)) for name in names]
    n_text = (f"{n_values[0]} paired development seeds per arm" if len(set(n_values)) == 1 else
              ", ".join(f"{_label(str(name))}: {n}" for name, n in zip(names, n_values, strict=True)))
    if "newly_evaluated_games" in report:
        n_text += f" | new games: {report['newly_evaluated_games']}; reused: {report['reference_games_reused']}"
    figure.suptitle("Fixed-seed gameplay development comparison\n" + n_text +
                    " | descriptive only; final 500-seed acceptance is reserved", fontsize=14)
    outputs = [run / "gameplay-comparison.png", run / "gameplay-comparison.svg"]
    for output in outputs:
        figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    for output in plot(args.run.resolve()):
        print(output)

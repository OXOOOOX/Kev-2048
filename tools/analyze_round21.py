"""Read the completed R21 artifacts, check endpoint exports and plot paired curves."""

import argparse
import json
from pathlib import Path
import re

import torch
from safetensors.torch import load_file

from kev2048_release import round15_review, round21_lora
from kev2048_release.data import digest, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    result = json.loads((root / "result.json").read_text())
    config = json.loads((root / "configuration.json").read_text())
    execution = json.loads((root / "execution.json").read_text())
    if result["status"] != "completed" or result["final_test_seeds_used"] != 0:
        raise ValueError("Expected a completed experiment with the final test pool untouched")
    for name, sha in {**config["inputs"], **execution["code"]}.items():
        if digest(Path(name)) != sha:
            raise ValueError("Bound experiment input or implementation changed: " + name)
    train = read(round21_lora.TRAIN)
    panel = read(round21_lora.DEV)
    initial = json.loads((root / "initial-full-train.json").read_text())
    baseline = json.loads((root / "baseline-fp32.json").read_text())["metrics"]
    original_adapter = load_file(root / "initial/adapter_model.safetensors")
    summary = dict(baseline_full_train=initial["metrics"], arms={}, paired_dev={},
                   validation=dict(bound_inputs_unchanged=True, focused_tests=3, final_test_seeds_used=0,
                                   full_suite_run=False, independent_epoch_replays=False))
    for arm, trial in result["trials"].items():
        if (trial["completed_epochs"], trial["optimizer_updates"], trial["train_rows_seen"]) != (5, 1250, 20000):
            raise ValueError("Incomplete or unmatched training budget")
        resume = round21_lora._resume(root / arm, trial["identity"])
        endpoint = root / arm / "epoch-005/checkpoint"
        head = torch.load(endpoint / "head.pt", map_location="cpu", weights_only=True)["head"]
        adapter = load_file(endpoint / "adapter_model.safetensors")
        for name, exported in (("head", head), ("adapter", adapter)):
            if exported.keys() != resume["model"][name].keys() or any(
                    not torch.equal(v, resume["model"][name][k]) for k, v in exported.items()):
                raise ValueError("Exported endpoint differs from the terminal training state")
        changed = [k for k, v in adapter.items() if not torch.equal(v, original_adapter[k])]
        layers = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in changed})
        if (arm == "head" and changed) or (arm == "lora" and layers != list(range(24))):
            raise ValueError("Updated layers do not match the declared training arm")
        train_predictions = json.loads((root / arm / "train-predictions.json").read_text())
        native = json.loads((root / f"{arm}-fp32-panel.json").read_text())
        during = json.loads((root / arm / "epoch-005/predictions.json").read_text())["dev"]
        error = max(abs(x - y) for a, b in zip(native["predictions"], during, strict=True)
                    for x, y in zip(a["probabilities"], b["probabilities"], strict=True))
        flips = sum(a["predicted"] != b["predicted"] for a, b in zip(native["predictions"], during, strict=True))
        summary["arms"][arm] = dict(full_train=trial["full_train"],
            canonical_train=round15_review.score(train, train_predictions),
            train_hard=trial["endpoint"]["train_hard"], native_dev=native["metrics"], native_panel=native["panel"],
            changed_adapter_tensors=len(changed), changed_adapter_layers=layers,
            terminal_export_exact=True, adam_steps=1250,
            batch_unmerged_vs_native_merged=dict(max_probability_error=error, argmax_disagreements=flips),
            history=[dict(epoch=e["epoch"], train_hits=e["train_monitor"]["best_hits"],
                          hard_hits=e["train_hard"]["best_hits"], dev_hits=e["dev"]["best_hits"],
                          dev_loss=e["dev"]["teacher_loss"], dev_cost=e["panel"]["all"]["mean_cost"],
                          dev_strict=e["panel"]["all"]["strict_errors"]) for e in trial["history"]])
    all_predictions = {name: json.loads((root / f"{name}-fp32-panel.json").read_text())["predictions"]
                       for name in ("initial", "head", "lora")}
    for before, after in (("initial", "head"), ("initial", "lora"), ("head", "lora")):
        corrected = regressed = 0
        for row, a, b in zip(panel, all_predictions[before], all_predictions[after], strict=True):
            old, new = a["predicted"] in row["best_actions"], b["predicted"] in row["best_actions"]
            corrected += not old and new
            regressed += old and not new
        summary["paired_dev"][before + "_to_" + after] = dict(corrected=corrected, regressed=regressed)
    events = [json.loads(line) for line in (root / "progress.jsonl").read_text().splitlines()]
    summary["elapsed_seconds"] = next(e["elapsed_seconds"] for e in reversed(events) if e["phase"] == "completed")
    write(root / "analysis.json", summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    definitions = [
        ("Training monitor agreement (512 boards)", lambda e: 100 * e["train_monitor"]["best_rate"], "%"),
        ("Development agreement (256 boards)", lambda e: 100 * e["dev"]["best_rate"], "%"),
        ("Development teacher cost (lower is better)", lambda e: e["panel"]["all"]["mean_cost"], "Normalized cost"),
        ("Development severe mistakes (lower is better)", lambda e: e["panel"]["all"]["strict_errors"], "Boards / 256"),
    ]
    for ax, (title, value, unit) in zip(axes.flat, definitions, strict=True):
        for arm, color, label in (("head", "#607d8b", "Head only"), ("lora", "#1767c0", "LoRA + head")):
            history = [baseline] + result["trials"][arm]["history"]
            ax.plot(range(6), [value(e) for e in history], "o-", color=color, label=label, linewidth=2)
        ax.set(title=title, xlabel="Additional epochs on the same 4k boards", ylabel=unit, xticks=range(6))
        ax.grid(alpha=.18)
        ax.legend(frameon=False)
    fig.suptitle("R21: matched 4k teacher-only training, one seed, five fixed epochs", fontsize=14)
    args.plot.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.plot, dpi=150)
    plt.close(fig)
    compact = {k: summary[k] for k in ("baseline_full_train", "paired_dev", "elapsed_seconds")}
    compact["arms"] = {arm: {k: values[k] for k in ("full_train", "train_hard", "native_dev", "history",
        "changed_adapter_tensors", "changed_adapter_layers", "batch_unmerged_vs_native_merged")}
                       for arm, values in summary["arms"].items()}
    print(json.dumps(compact, ensure_ascii=True))


if __name__ == "__main__":
    main()

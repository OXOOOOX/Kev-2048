"""Verify R22's terminal export and compare its three epochs with archived controls."""

import argparse
import json
from pathlib import Path
import re

import torch
from safetensors.torch import load_file

from kev2048_release import round15_review, round21_lora, round21_lora_fit as fit
from kev2048_release.data import digest, read, write


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pair(rows, before, after):
    corrected = regressed = 0
    for row, a, b in zip(rows, before, after, strict=True):
        old, new = a["predicted"] in row["best_actions"], b["predicted"] in row["best_actions"]
        corrected += not old and new
        regressed += old and not new
    return dict(corrected=corrected, regressed=regressed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    result, config = load(root / "result.json"), load(root / "configuration.json")
    parent = Path(config["parent_run"])
    trial = result["trial"]
    if (result["status"], trial["completed_epochs"], trial["optimizer_updates"], trial["train_rows_seen"],
            result["head_training_updates_added"], result["fresh_games"], result["final_test_seeds_used"]) != (
            "completed", 3, 750, 12000, 0, 0, 0):
        raise ValueError("Unexpected completion state or experiment budget")
    for path, sha in {**config["inputs"], **config["implementation"], **trial["files"]}.items():
        if digest(Path(path)) != sha:
            raise ValueError("Bound evidence changed: " + path)
    resume = round21_lora._resume(root / "lora", trial["identity"])
    if (resume["epoch"], resume["offset"]) != (4, 0):
        raise ValueError("Resume is not the complete third-epoch state")
    if [g["lr"] for g in resume["optimizer"]["param_groups"]] != [2e-5, 2e-6]:
        raise ValueError("Terminal optimizer has an unexpected learning rate")
    checkpoint = root / "lora/epoch-003/checkpoint"
    head = torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True)["head"]
    adapter = load_file(checkpoint / "adapter_model.safetensors")
    for name, exported in (("head", head), ("adapter", adapter)):
        expected = resume["model"][name]
        if exported.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in exported.items()):
            raise ValueError("Exported endpoint differs from the actual training state")
    original = load_file(parent / "initial/adapter_model.safetensors")
    changed = [k for k, v in adapter.items() if not torch.equal(v, original[k])]
    layers = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in changed})
    if layers != list(range(24)) or len(changed) != trial["changed_adapter_tensors"]:
        raise ValueError("Adapter changes differ from the declared parameter scope")
    train, dev = read(round21_lora.TRAIN), read(round21_lora.DEV)
    baseline = load(parent / "baseline-fp32.json")
    initial = load(parent / "initial-full-train.json")
    head_full = load(root / "reused-head-epoch3-full-train.json")
    lora_full = load(root / "lora/train-predictions.json")
    if (fit.metrics(train, head_full["predictions"]) != head_full["metrics"]
            or fit.metrics(train, lora_full) != trial["full_train"]):
        raise ValueError("Full-training-set metrics differ from saved predictions")
    if fit.metrics(train, initial["predictions"]) != initial["metrics"]:
        raise ValueError("Initial full-training-set statistics differ from saved predictions")
    if [e["epoch"] for e in result["comparison"]] != [1, 2, 3]:
        raise ValueError("Comparison does not contain exactly the three registered epochs")
    comparison, paired = [], []
    for entry in result["comparison"]:
        e = entry["epoch"]
        predicted = load(root / f"lora/epoch-{e:03d}/predictions.json")
        metrics = entry["low_lr_lora"]
        if (metrics != trial["history"][e - 1]
                or entry["head"] != load(parent / f"head/epoch-{e:03d}/metrics.json")
                or entry["original_lr_lora"] != load(parent / f"lora/epoch-{e:03d}/metrics.json")):
            raise ValueError("Report differs from the bound same-epoch evidence")
        indices, hard = config["train_monitor_indices"], set(config["hard_indices"])
        monitor_rows = [train[i] for i in indices]
        hard_rows = [train[i] for i in indices if i in hard]
        hard_predictions = [p for i, p in zip(indices, predicted["train_monitor"], strict=True) if i in hard]
        if (fit.metrics(monitor_rows, predicted["train_monitor"]) != metrics["train_monitor"]
                or fit.metrics(hard_rows, hard_predictions) != metrics["train_hard"]):
            raise ValueError("Training-monitor statistics differ from saved predictions")
        if (fit.metrics(dev, predicted["dev"]) != metrics["dev"]
                or round15_review.score(dev, predicted["dev"]) != metrics["panel"]):
            raise ValueError("Development statistics differ from saved predictions")
        comparison.append(dict(epoch=e, **{arm: dict(
            train_hits=entry[arm]["train_monitor"]["best_hits"],
            hard_hits=entry[arm]["train_hard"]["best_hits"],
            dev_hits=entry[arm]["dev"]["best_hits"],
            dev_loss=entry[arm]["dev"]["teacher_loss"],
            dev_cost=entry[arm]["panel"]["all"]["mean_cost"],
            dev_strict=entry[arm]["panel"]["all"]["strict_errors"],
            groups=entry[arm]["panel"]) for arm in ("head", "original_lr_lora", "low_lr_lora")}))
        before = {arm: load(parent / arm / f"epoch-{e:03d}/predictions.json")["dev"] for arm in ("head", "lora")}
        before["initial"] = baseline["predictions"]["dev"]
        paired.append(dict(epoch=e, **{arm + "_to_low_lr": pair(dev, p, predicted["dev"]) for arm, p in before.items()}))
    endpoint = load(root / "lora-fp32-panel.json")
    if endpoint != result["fp32_endpoint"] or any(digest(checkpoint / name) != sha
            for name, sha in endpoint["checkpoint_files"].items()):
        raise ValueError("Native endpoint binding differs from the exported checkpoint")
    during = load(root / "lora/epoch-003/predictions.json")["dev"]
    parity = dict(probability_error=max(abs(x - y)
        for a, b in zip(during, endpoint["predictions"], strict=True)
        for x, y in zip(a["probabilities"], b["probabilities"], strict=True)),
        argmax_disagreements=sum(a["predicted"] != b["predicted"]
            for a, b in zip(during, endpoint["predictions"], strict=True)))
    if (parity != endpoint["batch_vs_native"] or parity["argmax_disagreements"] != 0
            or fit.metrics(dev, endpoint["predictions"]) != endpoint["metrics"]
            or round15_review.score(dev, endpoint["predictions"]) != endpoint["panel"]):
        raise ValueError("Native endpoint parity or saved metric verification failed")
    events = [json.loads(line) for line in (root / "progress.jsonl").read_text().splitlines()]
    summary = dict(
        comparison=comparison, paired_dev=paired,
        full_train=dict(initial=initial["metrics"], head_epoch3=head_full["metrics"], low_lr_lora_epoch3=trial["full_train"]),
        validation=dict(bound_inputs_unchanged=True, terminal_export_exact=True, adam_steps=750,
            adapter_tensors_changed=len(changed), adapter_layers_changed=layers,
            focused_tests=2, full_suite_run=False, independent_epoch_replays=False,
            initial_parity=load(root / "initial-parity.json"), endpoint_parity=endpoint["batch_vs_native"],
            head_training_updates_added=0, fresh_games=0, final_test_seeds_used=0),
        elapsed_seconds=next(e["elapsed_seconds"] for e in reversed(events) if e["phase"] == "completed"))
    write(root / "analysis.json", summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), constrained_layout=True)
    definitions = [
        ("Training agreement (512 monitored boards)", lambda m: 100 * m["train_monitor"]["best_rate"], "%"),
        ("Development agreement (256 boards)", lambda m: 100 * m["dev"]["best_rate"], "%"),
        ("Development teacher cost (lower is better)", lambda m: m["panel"]["all"]["mean_cost"], "Normalized cost"),
        ("Development severe mistakes (lower is better)", lambda m: m["panel"]["all"]["strict_errors"], "Boards / 256")]
    for ax, (title, value, unit) in zip(axes.flat, definitions, strict=True):
        for arm, color, label in (("head", "#718096", "Head only (reused)"),
                ("original_lr_lora", "#ba7654", "LoRA 1e-5 (reused)"),
                ("low_lr_lora", "#2563ab", "LoRA 2e-6 (new)")):
            history = [baseline["metrics"]] + [e[arm] for e in result["comparison"]]
            ax.plot(range(4), [value(m) for m in history], "o-", color=color, label=label, linewidth=2)
        ax.set(title=title, xlabel="Additional epochs on the same 4k boards", ylabel=unit, xticks=range(4))
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("R22: lower LoRA learning rate, same 4k boards, one seed, three epochs", fontsize=14)
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=150)
    plt.close(fig)
    print(json.dumps({k: summary[k] for k in ("full_train", "paired_dev", "validation", "elapsed_seconds")}))


if __name__ == "__main__":
    main()

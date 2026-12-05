"""Verify the gated last-four-layer experiment and publish its completed comparison."""

import argparse
import json
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

from kev2048_release import experiment, round15_review, round21_lora, round21_lora_fit as fit
from kev2048_release import round22_lora_lr as low, round23_scope as scope
from kev2048_release.data import digest, read, write


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(rows, before, after):
    corrected = regressed = 0
    for row, a, b in zip(rows, before, after, strict=True):
        old, new = a["predicted"] in row["best_actions"], b["predicted"] in row["best_actions"]
        corrected += not old and new
        regressed += old and not new
    return dict(corrected=corrected, regressed=regressed)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    result, config, execution = (load(root / n) for n in ("result.json", "configuration.json", "execution.json"))
    parent, full_parent = Path(config["parent_run"]), Path(config["low_lr_reference_run"])
    trial, n = result["trial"], result["trial"]["completed_epochs"]
    low._check_hashes({**config["inputs"], **config["implementation"], **trial["files"]})
    baseline = load(parent / "baseline-fp32.json")
    decision = scope.continuation(trial["history"][:3], baseline["metrics"], config["continuation_policy"])
    saved_decision = load(root / "continuation.json")
    if (any(saved_decision[k] != v for k, v in decision.items()) or trial["continuation"] != saved_decision
            or saved_decision["configuration_identity"] != config["identity"]
            or result["configuration_identity"] != config["identity"]):
        raise ValueError("Sealed gate or experiment identity differs from its evidence")
    low._check_hashes(saved_decision["metric_files"])
    if (result["status"], n, trial["optimizer_updates"], trial["train_rows_seen"],
            result["head_training_updates_added"], result["fresh_games"], result["final_test_seeds_used"]) != (
            "completed", decision["target_epochs"], n * 250, n * 4000, 0, 0, 0):
        raise ValueError("Training exceeded or did not complete its gated budget")
    if n not in (3, 5) or [e["epoch"] for e in result["comparison"]] != list(range(1, n + 1)):
        raise ValueError("Incomplete epoch comparison")
    resume = round21_lora._resume(root / "lora", trial["identity"])
    if (resume["epoch"], resume["offset"]) != (n + 1, 0):
        raise ValueError("Resume is not the terminal epoch state")
    if ([g["param_names"] for g in resume["optimizer"]["param_groups"]] != execution["scope"]["parameter_names"]
            or [g["lr"] for g in resume["optimizer"]["param_groups"]] != [2e-5, 2e-6]):
        raise ValueError("Terminal optimizer scope or learning rates changed")
    checkpoint = root / f"lora/epoch-{n:03d}/checkpoint"
    head = torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True)["head"]
    adapter = load_file(checkpoint / "adapter_model.safetensors")
    for name, exported in (("head", head), ("adapter", adapter)):
        expected = resume["model"][name]
        if exported.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in exported.items()):
            raise ValueError("Terminal export differs from actual optimizer endpoint")
    changes = scope.adapter_changes(load_file(parent / "initial/adapter_model.safetensors"), adapter)
    if any(trial[k] != v for k, v in changes.items()) or changes["frozen_adapter_tensors_unchanged"] != 310:
        raise ValueError("Actual adapter changes differ from the frozen-prefix recipe")
    train, dev = read(round21_lora.TRAIN), read(round21_lora.DEV)
    initial = load(parent / "initial-full-train.json")
    head_full = (load(full_parent / "reused-head-epoch3-full-train.json")["predictions"] if n == 3
                 else load(parent / "head/train-predictions.json"))
    train_predictions = load(root / "lora/train-predictions.json")
    if (result["reused_head_full_train"]["epoch"] != n
            or fit.metrics(train, head_full) != result["reused_head_full_train"]["metrics"]
            or fit.metrics(train, train_predictions) != trial["full_train"]
            or round15_review.score(train, train_predictions) != trial["canonical_full_train"]
            or fit.metrics(train, initial["predictions"]) != initial["metrics"]):
        raise ValueError("Full-training-set statistics do not match saved predictions")
    comparison, pairings = [], []
    for entry in result["comparison"]:
        e = entry["epoch"]
        pred = load(root / f"lora/epoch-{e:03d}/predictions.json")
        metrics = entry["last4_lora"]
        before = {"initial": baseline["predictions"]["dev"]}
        if (metrics != trial["history"][e - 1]
                or metrics != load(root / f"lora/epoch-{e:03d}/metrics.json")
                or entry["head"] != load(parent / f"head/epoch-{e:03d}/metrics.json")
                or entry["full_lora"] != (load(full_parent / f"lora/epoch-{e:03d}/metrics.json") if e <= 3 else None)):
            raise ValueError("Comparison is not bound to same-epoch observations")
        indices, hard = config["train_monitor_indices"], set(config["hard_indices"])
        monitor = [train[i] for i in indices]
        hard_rows = [train[i] for i in indices if i in hard]
        hard_pred = [p for i, p in zip(indices, pred["train_monitor"], strict=True) if i in hard]
        if (fit.metrics(monitor, pred["train_monitor"]) != metrics["train_monitor"]
                or fit.metrics(hard_rows, hard_pred) != metrics["train_hard"]
                or fit.metrics(dev, pred["dev"]) != metrics["dev"]
                or round15_review.score(dev, pred["dev"]) != metrics["panel"]):
            raise ValueError("Stored epoch statistics differ from predictions")
        before["head"] = load(parent / f"head/epoch-{e:03d}/predictions.json")["dev"]
        if e <= 3:
            before["full_lora"] = load(full_parent / f"lora/epoch-{e:03d}/predictions.json")["dev"]
        pairings.append(dict(epoch=e, **{k: paired(dev, p, pred["dev"]) for k, p in before.items()}))
        comparison.append(dict(epoch=e, **{arm: None if entry[arm] is None else dict(
            monitor_hits=entry[arm]["train_monitor"]["best_hits"], hard_hits=entry[arm]["train_hard"]["best_hits"],
            dev_hits=entry[arm]["dev"]["best_hits"], dev_loss=entry[arm]["dev"]["teacher_loss"],
            dev_cost=entry[arm]["panel"]["all"]["mean_cost"], dev_severe=entry[arm]["panel"]["all"]["strict_errors"],
            groups=entry[arm]["panel"]) for arm in ("head", "full_lora", "last4_lora")}))
    endpoint = load(root / "lora-fp32-panel.json")
    if (endpoint != result["fp32_endpoint"] or digest(root / "lora-fp32-panel.json") != result["fp32_endpoint_sha256"]
            or any(digest(checkpoint / name) != sha for name, sha in endpoint["checkpoint_files"].items())):
        raise ValueError("Native endpoint binding changed")
    during = load(root / f"lora/epoch-{n:03d}/predictions.json")["dev"]
    parity = dict(probability_error=max(abs(x - y) for a, b in zip(during, endpoint["predictions"], strict=True)
        for x, y in zip(a["probabilities"], b["probabilities"], strict=True)),
        argmax_disagreements=sum(a["predicted"] != b["predicted"] for a, b in zip(during, endpoint["predictions"], strict=True)))
    if (parity != endpoint["batch_vs_native"] or parity["argmax_disagreements"] != 0
            or parity["probability_error"] > 1e-4
            or fit.metrics(dev, endpoint["predictions"]) != endpoint["metrics"]
            or round15_review.score(dev, endpoint["predictions"]) != endpoint["panel"]):
        raise ValueError("Native predictions or statistics differ from the recorded parity")
    events = [json.loads(line) for line in (root / "progress.jsonl").read_text().splitlines()]
    finished = next(e for e in reversed(events) if e["phase"] == "completed")
    gate_event_order_verified = None
    if n == 5:
        gate_indices = [i for i, e in enumerate(events) if e["phase"] == "continuation_decision"]
        if gate_indices:
            gate_index = gate_indices[0]
            later_index = next(i for i, e in enumerate(events) if e["phase"] == "fit" and e["epoch"] == 4)
            if gate_index >= later_index or not events[gate_index]["extend_to_five"]:
                raise ValueError("Extended training preceded its continuation decision")
            gate_event_order_verified = True
        else:
            # A crash can occur after sealing the gate but before its event append.
            # The matching gate/terminal state above is valid; event timing is unproven.
            gate_event_order_verified = False
    summary = dict(completed_epochs=n, continuation=saved_decision, comparison=comparison, paired_dev=pairings,
        full_train=dict(initial=initial["metrics"], matched_head=result["reused_head_full_train"]["metrics"],
                        last4_lora=trial["full_train"]),
        validation=dict(bound_inputs_unchanged=True, terminal_export_exact=True, adam_steps=n * 250, **changes,
            focused_tests=3, full_suite_run=False, independent_epoch_replays=False,
            gate_event_order_verified=gate_event_order_verified,
            initial_parity=load(root / "initial-parity.json"), first_update=load(root / "first-update-scope.json"),
            endpoint_parity=parity, head_training_updates_added=0, fresh_games=0, final_test_seeds_used=0),
        elapsed_seconds=finished["elapsed_seconds"])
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
                                 ("full_lora", "#ba7654", "All 24 LoRA layers, 2e-6 (reused)"),
                                 ("last4_lora", "#2563ab", "Last 4 LoRA layers, 2e-6 (new)")):
            history = [baseline["metrics"]] + [e[arm] for e in result["comparison"] if e[arm] is not None]
            ax.plot(range(len(history)), [value(m) for m in history], "o-", color=color, label=label, linewidth=2)
        if n == 5:
            ax.axvline(3, color="#777777", linestyle=":", alpha=.5)
        ax.set(title=title, xlabel="Additional epochs on the same 4k boards", ylabel=unit, xticks=range(n + 1))
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"R23: last-four-layer LoRA, same 4k boards, one seed, endpoint epoch {n}", fontsize=14)
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=150)
    plt.close(fig)
    # Publish a verified terminal status without modifying the hash-bound training source.
    publisher = experiment.Events(root)
    publisher.start = time.monotonic() - finished["elapsed_seconds"] - (time.monotonic() - started)
    publisher.emit("verification_complete", status="completed", completed_epochs=n,
                   result_sha256=digest(root / "result.json"), analysis_sha256=digest(root / "analysis.json"),
                   final_test_seeds_used=0)
    print(json.dumps({k: summary[k] for k in ("completed_epochs", "full_train", "paired_dev", "validation", "elapsed_seconds")}))


if __name__ == "__main__":
    main()

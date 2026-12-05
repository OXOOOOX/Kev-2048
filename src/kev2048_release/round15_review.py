"""Review a saved epoch and diagnose fitting before changing the 4k recipe."""

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import experiment, feature_cache, head_fit, improve, improve_fit, native
from . import round10_fit, round12_fit, round15_data
from .assets import FILES
from .data import digest, read, write
from .preparation import RunLock, identity
from .staged_gameplay import read_object


ROOTS = {
    "teacher": "round10-teacher-4k-20261123",
    "onpolicy": "round12-onpolicy-4k-20261123",
    "restored": "round14-keep-teacher-128-20261124",
    "fresh": "round13-fresh-paired-4k-20261123",
}
CUTOFFS = {"early": 9186.25, "middle": 31651.5}
E11 = "restored-4000-kl0-epoch11"


def roots():
    return {key: (Path("runs") / name).resolve() for key, name in ROOTS.items()}


def verify_snapshot(out):
    original = read_object(out / "source-snapshot.json")
    for name, expected in original.items():
        path = Path(name)
        if digest(path) != expected["sha256"] or path.stat().st_mtime_ns != expected["mtime_ns"]:
            raise ValueError(f"A protected source artifact changed: {name}")
    return len(original)


def checked_report(folder):
    report = improve.read_json(folder / "result.json")
    if report is not None:
        if report["status"] != "completed":
            raise ValueError("Incomplete report cannot be reused")
        for name, expected in report.get("files", {}).items():
            if digest(folder / name) != expected:
                raise ValueError(f"Saved evidence changed: {folder / name}")
    return report


def bind(out):
    sources = roots()
    manifest = round15_data.prepare(out, sources["teacher"], sources["onpolicy"],
                                    sources["restored"], sources["fresh"])
    old = read_object(sources["restored"] / "resolved-config.json")
    value = dict(plan_sha256=digest(out / "plan.json"), data_identity=manifest["identity"],
                 source_snapshot_sha256=digest(out / "source-snapshot.json"),
                 implementation_sha256=digest(Path(__file__)),
                 config=old["config"], sources={key: str(path) for key, path in sources.items()},
                 final_seed_list_sha256=old["final_seed_list_sha256"], final_test_seeds_used=0)
    value["identity"] = identity(value)
    improve.lock_json(out / "resolved-config.json", value)
    return value


def archived(root, split, device):
    config = read_object(root / "resolved-config.json")["config"]
    path = (Path(config["data"]) / "dev.jsonl" if split == "dev" else root / f"data/{split}.jsonl")
    rows = read(path)
    manifest = read_object(root / "features/manifest.json")
    if manifest["splits"][split]["rows_sha256"] != round10_fit._rows_hash(rows):
        raise ValueError("Sealed feature rows changed")
    return rows, round12_fit._read_sealed_split(root, split, rows, manifest, device)


def load_head(checkpoint, device):
    return round10_fit._load_head(checkpoint, device)[0]


def score(rows, predictions):
    if len(rows) != len(predictions) or not rows:
        raise ValueError("Metrics require aligned nonempty board predictions")
    records = []
    for row, prediction in zip(rows, predictions, strict=True):
        moves = row["valid_moves"]
        probs = prediction["probabilities"]
        index = max(range(len(moves)), key=probs.__getitem__)
        if moves[index] != prediction["predicted"]:
            raise ValueError("Stored prediction differs from legal argmax")
        cost = improve_fit.action_costs(row)[index]
        gap = max(row["action_values"].values()) - row["action_values"][moves[index]]
        threshold = CUTOFFS.get(row["stage"])
        records.append(dict(tile=row.get("max_tile", max(max(line) for line in row["board"])),
                            empty=row.get("empty_count", sum(v == 0 for line in row["board"] for v in line)),
                            episode=str(row.get("source_arm", row.get("source_policy", ""))) + "/" + str(row["episode_seed"]),
                            cost=cost, hit=moves[index] in row["best_actions"],
                            strict=(cost >= .5 and gap >= threshold) if threshold is not None else None))
    result = {}
    for name, chosen in (("all", records), *((str(tile), [r for r in records if r["tile"] == tile]) for tile in (64, 128)),
                         *((f"{tile}-empty-le2", [r for r in records if r["tile"] == tile and r["empty"] <= 2]) for tile in (64, 128))):
        if not chosen:
            continue
        episodes = defaultdict(list)
        for row in chosen:
            episodes[row["episode"]].append(row["cost"])
        result[name] = dict(rows=len(chosen), hits=sum(r["hit"] for r in chosen),
                            mean_cost=sum(r["cost"] for r in chosen) / len(chosen),
                            strict_errors=sum(r["strict"] is True for r in chosen),
                            strict_eligible_rows=sum(r["strict"] is not None for r in chosen),
                            episodes=len(episodes),
                            mean_cost_equal_episode=sum(sum(v) / len(v) for v in episodes.values()) / len(episodes))
    return result


def epoch11_gate(panel, teacher_panel):
    before, after = panel["epoch9"], panel["epoch11"]
    checks = dict(
        fewer_serious_64=after["64"]["strict_errors"] <= before["64"]["strict_errors"] - 2,
        lower_cost_64=after["64"]["mean_cost"] < before["64"]["mean_cost"],
        serious_128_guard=after["128"]["strict_errors"] <= before["128"]["strict_errors"] + 2,
        cost_128_guard=after["128"]["mean_cost"] <= before["128"]["mean_cost"] + .01,
        teacher_hits_guard=teacher_panel["epoch11"]["all"]["hits"] >= teacher_panel["epoch9"]["all"]["hits"] - 10)
    return dict(checks=checks, advance_to_games=all(checks.values()), final_test_seeds_used=0)


def export_epoch11(out, resolved, device):
    import torch
    from kev.checkpoint import read_meta

    folder = out / "epoch11"
    folder.mkdir(exist_ok=True)
    if report := checked_report(folder):
        return report
    original = Path(resolved["sources"]["restored"])
    source_id = read_object(original / "resolved-config.json")["identity"]
    state = experiment.load_fit_state(original / "training", source_id)
    if state["history"] != improve.read_json(original / "training/history.json") or state["history"][-1]["epoch"] != 11:
        raise ValueError("Expected the actual completed epoch eleven state")
    config = resolved["config"]
    metadata = read_meta(config["checkpoint"])
    checkpoint = experiment.save_best_checkpoint(folder, {**config, "mode": "saved_epoch11_review"}, metadata,
                                                  state["head_state"], resolved["identity"], 11)
    reloaded = read_meta(str(checkpoint))
    if reloaded.temperature != 1.0 or any(not torch.equal(reloaded.head[k].cpu(), v.cpu()) for k, v in state["head_state"].items()):
        raise ValueError("Epoch eleven export changed weights")
    if any(digest(checkpoint / name) != digest(Path(config["checkpoint"]) / name) for name in FILES):
        raise ValueError("Frozen adapter or tokenizer changed")
    dev_rows, features = archived(Path(resolved["sources"]["teacher"]), "dev", device)
    predictions = improve_fit.predict(load_head(checkpoint, device), dev_rows, features)
    improve.lock_json(folder / "dev-predictions.json", predictions)
    counts = score(dev_rows, predictions)
    if counts["all"]["hits"] != state["history"][-1]["dev"]["best_hits"]:
        raise ValueError("Actual epoch eleven predictions differ from original training")
    files = {"checkpoint/" + name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    files["dev-predictions.json"] = digest(folder / "dev-predictions.json")
    report = dict(status="completed", identity=resolved["identity"], arm=E11, epoch=11,
                  checkpoint=str(checkpoint), predictions=str(folder / "dev-predictions.json"),
                  checkpoint_files={name: digest(checkpoint / name) for name in ("head.pt", *FILES)},
                  dev_metrics=counts, files=files, source_state=read_object(original / "training/state.json"),
                  final_test_seeds_used=0)
    improve.lock_json(folder / "result.json", report)
    return report


def panel_features(out, resolved, device, rows):
    folder = out / "review"
    folder.mkdir(exist_ok=True)
    path = folder / "panel.features"
    key = identity([resolved["identity"], digest(out / "data/panel.jsonl"), "official_single_fp32"])
    counts = [len(r["valid_moves"]) for r in rows]
    features, error = feature_cache.read_features(path, key, counts, 1024, device)
    if features is not None:
        manifest = read_object(folder / "features.json")
        if manifest["file_sha256"] != digest(path) or manifest["key"] != key:
            raise ValueError("Fixed selfplay features changed")
        return features
    if path.exists() or (folder / "result.json").exists():
        raise ValueError(f"Invalid existing selfplay feature evidence: {error}")
    config = resolved["config"]
    tokenizer, model, meta = native.local_model(Path(config["base"]), Path(config["checkpoint"]), device)
    features = []
    for start in range(0, len(rows), 32):
        features.extend(experiment.official_features(tokenizer, model, rows[start:start + 32]))
        print(json.dumps(dict(phase="fixed_selfplay_encoding", rows=len(features), total=len(rows))), flush=True)
    probe = list(range(0, len(rows), 8))
    check = native.parity(tokenizer, model, [rows[i] for i in probe], [features[i] for i in probe])
    feature_cache.write_features(path, key, features, counts, 1024)
    improve.lock_json(folder / "features.json", dict(key=key, rows=len(rows), file_sha256=digest(path),
                                                    encoder=native._encoding_identity(tokenizer, model, meta, device), parity=check))
    del tokenizer, model
    gc.collect()
    return features


def review(out, resolved, device):
    folder = out / "review"
    folder.mkdir(exist_ok=True)
    if previous := checked_report(folder):
        return previous
    export = export_epoch11(out, resolved, device)
    source = resolved["sources"]
    checkpoints = {"teacher": Path(source["teacher"]) / "training/checkpoint",
                   "onpolicy": Path(source["onpolicy"]) / "training/checkpoint",
                   "epoch9": Path(source["restored"]) / "training/checkpoint", "epoch11": Path(export["checkpoint"])}
    heads = {key: load_head(path, device) for key, path in checkpoints.items()}
    boards = read(out / "data/panel.jsonl")
    features = panel_features(out, resolved, device, boards)
    teacher_rows, teacher_features = archived(Path(source["teacher"]), "panel", device)
    results, normal = {}, {}
    for arm, head in heads.items():
        predictions = improve_fit.predict(head, boards, features)
        improve.lock_json(folder / f"{arm}-predictions.json", predictions)
        results[arm] = score(boards, predictions)
        normal[arm] = score(teacher_rows, improve_fit.predict(head, teacher_rows, teacher_features))
    parity = []
    traces = {}
    for i, row in enumerate(boards):
        trace = row["trace_path"]
        if trace not in traces:
            traces[trace] = read(Path(trace))
        actual = traces[trace][row["ply"]]
        arm = "teacher" if row["source_arm"] == round15_data.ARMS[0] else "onpolicy"
        probs = improve.read_json(folder / f"{arm}-predictions.json")[i]["probabilities"]
        error = max(abs(actual["probabilities"][move] - p) for move, p in zip(row["valid_moves"], probs, strict=True))
        if error > 1e-5 or row["valid_moves"][probs.index(max(probs))] != actual["action"]:
            raise ValueError("Fixed selfplay encoding does not reproduce the archived source decision")
        parity.append(error)
    report = dict(status="completed", identity=resolved["identity"], selfplay=results, teacher_panel=normal,
                  archived_action_parity=dict(rows=len(boards), max_probability_error=max(parity)),
                  gate=epoch11_gate(results, normal), final_test_seeds_used=0,
                  interpretation="Development panels; no new whole-game outcome is implied.",
                  files={p.name: digest(p) for p in folder.iterdir() if p.is_file()})
    improve.lock_json(folder / "result.json", report)
    print(json.dumps(dict(phase="epoch11_screen", **report["gate"])), flush=True)
    return report


def diagnostic_features(rows, pool):
    result = []
    for row in rows:
        original, features = pool[row["source_run"]]
        index = row["source_index"]
        if any(row[key] != original[index][key] for key in ("board", "valid_moves", "best_actions", "action_values")):
            raise ValueError("Diagnostic feature source does not match its original board")
        result.append(features[index])
    return result


def diagnostics(out, resolved, device):
    import torch
    from kev.checkpoint import read_meta
    from kev.model import PointerHead

    folder = out / "learnability"
    folder.mkdir(exist_ok=True)
    if previous := checked_report(folder):
        return previous
    config = resolved["config"]
    recipe = read_object(out / "plan.json")["learnability"]
    meta = read_meta(config["checkpoint"])
    pool = {str(Path(resolved["sources"][key])): archived(Path(resolved["sources"][key]), "train", device)
            for key in ("teacher", "onpolicy")}
    valid = read(out / "data/learn-validation.jsonl")
    valid_features = diagnostic_features(valid, pool)
    summaries = {}
    for size in recipe["sizes"]:
        trial = folder / str(size)
        trial.mkdir(exist_ok=True)
        if old := checked_report(trial):
            summaries[str(size)] = old
            continue
        rows = read(out / f"data/learn-train-{size}.jsonl")
        features = diagnostic_features(rows, pool)
        head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(device)
        head.load_state_dict(meta.head)
        stages = []
        started = time.monotonic()
        for phase, lr, epochs in (("initial", recipe["initial_lr"], recipe["initial_max_epochs"]),
                                  ("lower_lr", recipe["fallback_lr"], recipe["fallback_max_epochs"])):
            phase_dir = trial / phase
            phase_dir.mkdir(exist_ok=True)
            fit = head_fit.FitConfig(lr=lr, kl_weight=0, weight_decay=0, batch_size=64,
                                    max_epochs=epochs, seed=recipe["seed"], improvement_threshold=.001, patience=100)
            phase_id = identity([resolved["identity"], size, phase, lr])
            state = experiment.load_fit_state(phase_dir, phase_id)
            def save(value):
                epoch = value["history"][-1]["epoch"]
                if epoch % 50 == 0 or value.get("stopped"):
                    experiment.save_fit_state(phase_dir, value, phase_id)
                    write(phase_dir / "history.json", value["history"])
                    print(json.dumps(dict(phase="learnability", size=size, schedule=phase, epoch=epoch,
                                          train_hits=value["history"][-1]["train"]["best_hits"],
                                          holdout_hits=value["history"][-1]["dev"]["best_hits"])), flush=True)
            state = improve_fit.fit(head, rows, features, valid, valid_features, fit, improve_fit.Recipe(),
                                    state=state, on_epoch=save, target_train_hit=recipe["target_train_hit"])
            head.load_state_dict(state["head_state"])
            end = state["history"][-1]
            stages.append(dict(phase=phase, lr=lr, epochs=end["epoch"], stop=state["stopped"],
                               train=end["train"], holdout=end["dev"]))
            if end["train"]["best_rate"] >= recipe["target_train_hit"]:
                break
        predictions = improve_fit.predict(head, rows, features)
        held_predictions = improve_fit.predict(head, valid, valid_features)
        improve.lock_json(trial / "train-predictions.json", predictions)
        improve.lock_json(trial / "holdout-predictions.json", held_predictions)
        train_score, holdout_score = score(rows, predictions), score(valid, held_predictions)
        report = dict(status="completed", identity=resolved["identity"], train_rows=size, validation_rows=len(valid),
                      target_met=train_score["all"]["hits"] / size >= recipe["target_train_hit"],
                      selection="terminal training-hit target or schedule limit; holdout never selects weights",
                      train=train_score, holdout=holdout_score, phases=stages, elapsed_seconds=time.monotonic() - started,
                      files={str(p.relative_to(trial)): digest(p) for p in trial.rglob("*") if p.is_file()},
                      final_test_seeds_used=0)
        improve.lock_json(trial / "result.json", report)
        summaries[str(size)] = report
        del head
        if size == min(recipe["sizes"]) and not report["target_met"]:
            break
    result = dict(status="completed", identity=resolved["identity"], trials=summaries,
                  all_sizes_learnable=len(summaries) == len(recipe["sizes"]) and all(r["target_met"] for r in summaries.values()),
                  files={str(p.relative_to(folder)): digest(p) for p in folder.rglob("*") if p.is_file()},
                  final_test_seeds_used=0)
    improve.lock_json(folder / "result.json", result)
    return result


def run(out, mode="all", device="cuda"):
    out = Path(out).resolve()
    with RunLock(out):
        resolved = bind(out)
        verify_snapshot(out)
        # Completed evidence can be inspected on CPU without loading the encoder.
        native.configure(SimpleNamespace(device=device, threads=2))
        report = review(out, resolved, device)
        learning = diagnostics(out, resolved, device) if mode in ("all", "diagnostics") else None
        verify_snapshot(out)
        return dict(status="completed", gate=report["gate"],
                    learnability=None if learning is None else learning["all_sizes_learnable"], final_test_seeds_used=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/round15-selection-learnability-20261124"))
    parser.add_argument("--mode", choices=("all", "review", "diagnostics"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.mode, args.device)))

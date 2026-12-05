"""One budgeted round of Kev head diagnostics, ablations, and candidate selection."""

from collections import Counter, defaultdict
import copy
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

from . import experiment, feature_cache
from .assets import FILES, ORIGINAL_DIGESTS
from .data import digest, read, write
from .preparation import Budget, RunLock, identity, load_plan, runtime_identity


PATHS = ("preparation", "data", "base", "checkpoint", "head_reference", "cache_run", "reference_run")
TIMES = ("planning_seconds", "lora_planning_seconds", "gameplay_planning_seconds")
SEED = 96729100
STAGE_WEIGHTS = (.50, .35, .15)
TRIALS = {
    "a-optimization": (None, 0.0),
    "b-stage-weight": (STAGE_WEIGHTS, 0.0),
    "c-action-cost": (STAGE_WEIGHTS, 0.5),
}
DIAGNOSTICS = {"diagnostic-lr8e-5": 8e-5, "diagnostic-lr3e-4": 3e-4}
REFERENCE_TRIAL = "lr8e-5-kl015"
CHECKPOINT_FILES = ("head.pt", *FILES)


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or set(config) != {"schema_version", "device", "threads", *PATHS, *TIMES}
            or config["schema_version"] != 1 or config["device"] != "cuda"):
        raise ValueError("Expected improve schema v1 with explicit CUDA")
    for name in PATHS:
        if not isinstance(config[name], str) or not config[name]:
            raise ValueError(f"Missing local path: {name}")
        config[name] = str(Path(config[name]).resolve())
    for name in ("threads", *TIMES):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"Expected positive integer: {name}")
    return config


def read_json(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def lock_json(path, value):
    if path.exists():
        if read_json(path) != json.loads(json.dumps(value, allow_nan=False)):
            raise ValueError(f"Previously recorded evidence changed: {path}")
    else:
        write(path, value)


def diagnostic_indices(rows, count=256):
    """Round robin over source/stage support, with at most one board per episode."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["stage"], row["source_policy"]].append(i)
    rng = random.Random(SEED)
    buckets = [groups[key] for key in sorted(groups)]
    for bucket in buckets:
        rng.shuffle(bucket)
    used, indices = set(), []
    while len(indices) < count and buckets:
        remaining = []
        for bucket in buckets:
            while bucket and rows[bucket[-1]]["episode_id"] in used:
                bucket.pop()
            if bucket:
                index = bucket.pop()
                indices.append(index)
                used.add(rows[index]["episode_id"])
                remaining.append(bucket)
            if len(indices) == count:
                break
        buckets = remaining
    if len(indices) != count:
        raise ValueError("Too few independent training episodes for the diagnostic sample")
    return indices


def resolve_inputs(config):
    from .prepared_data import verify_dataset

    data_root, prep = Path(config["data"]), Path(config["preparation"])
    plan = load_plan(prep)
    manifest_path = data_root / "manifest.json"
    manifest = read_json(manifest_path)
    if (manifest["status"] != "ready" or not verify_dataset(data_root, prep)["passed"]):
        raise ValueError("A verified, ready preparation dataset is required")
    rows = {name: read(data_root / file) for name, file in
            (("train", "train.jsonl"), ("dev", "dev.jsonl"), ("subset", "train-2000.jsonl"))}
    if {key: len(value) for key, value in rows.items()} != {"train": 8000, "dev": 2000, "subset": 2000}:
        raise ValueError("This round requires the original 8,000/2,000 boards and 2,000-board subset")
    experiment.subset_indices(rows["train"], rows["subset"])
    snapshot, files = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    files["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    if files["checkpoint/head.pt"] != ORIGINAL_DIGESTS["head.pt"]:
        raise ValueError("This experiment starts from the pinned official head")

    runtime = runtime_identity()
    data_manifest_sha, plan_sha = digest(manifest_path), digest(prep / "plan.json")
    sources, references = {}, {}
    cache_report = None
    for label, key, count in (("2k-kl015", "head_reference", 2000), ("8k-kl015", "cache_run", 8000)):
        directory = Path(config[key])
        previous = read_json(directory / "resolved-config.json")
        result = read_json(directory / "result.json")
        if (previous["identity"] != identity({k: v for k, v in previous.items() if k != "identity"})
                or result["identity"] != previous["identity"] or result["status"] != "completed"
                or result["train_rows"] != count or result["dev_rows"] != 2000
                or previous["data_manifest_sha256"] != data_manifest_sha
                or previous["preparation_plan_sha256"] != plan_sha or previous["data_files"] != manifest["files"]
                or previous["runtime"] != runtime or previous["files"] != files
                or any(previous["config"][p] != config[p] for p in ("data", "preparation", "base", "checkpoint"))):
            raise ValueError(f"The original training evidence is incompatible: {label}")
        for name, sha in previous["implementation_sha256"].items():
            if digest(Path(__file__).with_name(name)) != sha:
                raise ValueError(f"Original training implementation changed: {name}")
        folder = directory / REFERENCE_TRIAL
        trial = experiment.completed_trial(folder, previous["identity"])
        if not trial or [r for r in result["trials"] if r["trial"] == REFERENCE_TRIAL] != [trial]:
            raise ValueError(f"Missing verified reference predictions: {label}")
        for path in (directory / "resolved-config.json", directory / "result.json", folder / "result.json",
                     folder / "dev-predictions.json"):
            sources[str(path)] = digest(path)
        references[label] = read_json(folder / "dev-predictions.json")
        if label == "8k-kl015":
            cache_report = result["feature_cache"]
    cache_path = Path(config["cache_run"]) / "feature-cache.json"
    cache = read_json(cache_path)
    if cache is None or cache != cache_report:
        raise ValueError("The 8k feature cache descriptor changed")
    sources[str(cache_path)] = digest(cache_path)
    game_ref = Path(config["reference_run"])
    for name in ("resolved-config.json", "result.json", "inference-plan.json"):
        sources[str(game_ref / name)] = digest(game_ref / name)
    game_inputs = read_json(game_ref / "resolved-config.json")
    if (game_inputs["config"]["experiment"] != config["head_reference"]
            or game_inputs["plan_sha256"] != plan_sha
            or game_inputs["screening_seeds"] != plan["seeds"]["gameplay_dev"][:30]
            or game_inputs["final_test_seeds_used"] != 0):
        raise ValueError("Gameplay reference is not the original fixed-seed comparison")
    code_names = ("improve.py", "improve_fit.py", "experiment.py", "head_fit.py", "native.py",
                  "feature_cache.py", "preparation.py", "prepared_data.py")
    indices = diagnostic_indices(rows["train"])
    resolved = dict(schema_version=1, config=config, runtime=runtime, files=files,
                    data_manifest_sha256=data_manifest_sha, preparation_plan_sha256=plan_sha,
                    data_files=manifest["files"], references=sources,
                    implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in code_names},
                    diagnostic_indices_sha256=identity(indices), final_test_seeds_used=0,
                    final_seed_list_sha256=identity(plan["seeds"]["final_test"]))
    resolved["identity"] = identity(resolved)
    return resolved, snapshot, rows, cache, references, indices


def check_inputs_unchanged(resolved, snapshot):
    config = resolved["config"]
    base, checkpoint = Path(config["base"]), Path(config["checkpoint"])
    if (snapshot != feature_cache.frozen_inputs(base, checkpoint)
            or digest(checkpoint / "head.pt") != resolved["files"]["checkpoint/head.pt"]):
        raise ValueError("The original frozen model inputs changed")
    if any(digest(path) != sha for path, sha in resolved["references"].items()):
        raise ValueError("Reference evidence changed during the improvement run")
    if any(digest(Path(__file__).with_name(name)) != sha
           for name, sha in resolved["implementation_sha256"].items()):
        raise ValueError("Improvement code changed during the run")
    files = {**resolved["data_files"], "manifest.json": resolved["data_manifest_sha256"]}
    if (any(digest(Path(config["data"]) / name) != sha for name, sha in files.items())
            or digest(Path(config["preparation"]) / "plan.json") != resolved["preparation_plan_sha256"]):
        raise ValueError("Preparation data changed during the improvement run")


def cached_inputs(config, resolved, snapshot, rows, cache, events, deadline):
    from . import native
    import torch

    events.emit("loading_official_encoder")
    tokenizer, model, meta = native.local_model(Path(config["base"]), Path(config["checkpoint"]), config["device"])
    if any(p.requires_grad for p in model.parameters()) or model.head.temperature != 1.0:
        raise ValueError("Expected a fully frozen official model at temperature 1")
    encoder = native._encoding_identity(tokenizer, model, meta, config["device"])
    encoder["experiment_extraction"] = dict(mode="official_probs_head_inputs", batch_size=1,
                                             source=inspect.getsource(experiment.official_features))
    splits = {name: rows[name] for name in ("train", "dev")}
    lock = {"splits": {name: {"sha256": resolved["data_files"][name + ".jsonl"]} for name in splits}}
    master_key = feature_cache.cache_key(snapshot, lock, splits, encoder)
    loaded, checks = {}, {}
    for name, boards in splits.items():
        info = cache[name]
        if (info["master_key"] != master_key or info["encoder"] != encoder
                or info["split"] != name or info["rows"] != len(boards)):
            raise ValueError(f"Cached features do not match the official inputs: {name}")
        features = []
        for chunk in info["chunks"]:
            experiment.check_budget(deadline)
            offset = len(features)
            batch = boards[offset:offset + 512]
            path = Path(chunk["path"])
            key = identity(dict(master=master_key, split=name, offset=offset, count=len(batch), format=1))
            if (not batch or chunk["offset"] != offset or chunk["rows"] != len(batch)
                    or chunk["key"] != key or digest(path) != chunk["file_sha256"]):
                raise ValueError(f"Cached shard identity changed: {path}")
            values, error = feature_cache.read_features(path, key, [len(row["valid_moves"]) for row in batch],
                                                        model.lm.config.hidden_size, config["device"])
            if error:
                raise ValueError(f"Cannot reuse the original shard {path}: {error}")
            features.extend(values)
        if len(features) != len(boards):
            raise ValueError(f"Cached split lacks feature rows: {name}")
        probes = experiment.stratified_indices(boards)
        parity = native.parity(tokenizer, model, [boards[i] for i in probes], [features[i] for i in probes])
        checks[name] = dict(rows=len(features), master_key=master_key, hits=len(info["chunks"]),
                            parity=parity, shards={chunk["path"]: chunk["file_sha256"] for chunk in info["chunks"]})
        loaded[name] = features
        events.emit("feature_cache_reused", split=name, rows=len(features), shards=len(info["chunks"]), parity=parity)
    head = copy.deepcopy(model.head).requires_grad_(False).eval()
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return loaded, checks, head, meta


def changed_count(left, right):
    return sum(int((tensor.detach().cpu() != right[name].detach().cpu()).sum()) for name, tensor in left.items())


def fit_trial(name, out, resolved, head, meta, train, train_features, dev, dev_features, hyperparameters,
              recipe, events, deadline, diagnostic=False):
    from . import head_fit, improve_fit, native
    import torch

    folder = out / name
    folder.mkdir(exist_ok=True)
    run_identity = resolved["identity"]
    if prior := experiment.completed_trial(folder, run_identity):
        return prior
    state = experiment.load_fit_state(folder, run_identity)
    original = head.state_dict()

    def on_epoch(new_state):
        experiment.save_fit_state(folder, new_state, run_identity)
        write(folder / "history.json", new_state["history"])
        entry = new_state["history"][-1]
        if not diagnostic or entry["epoch"] % 10 == 0:
            events.emit("fit_epoch", trial=name, epoch=entry["epoch"], train_hit=entry["train"]["best_rate"],
                        train_teacher_loss=entry["train"]["teacher_loss"], dev_objective=entry["dev"]["objective"],
                        best_epoch=new_state["best_epoch"])

    events.emit("fitting", trial=name, next_epoch=state["next_epoch"] if state else 1)
    started = time.perf_counter()
    working = copy.deepcopy(head).requires_grad_(True)
    try:
        state = improve_fit.fit(working, train, train_features, dev, dev_features, hyperparameters, recipe,
                                state=state, on_epoch=on_epoch, deadline=deadline,
                                target_train_hit=.95 if diagnostic else None)
    except head_fit.BudgetStop as error:
        experiment.save_fit_state(folder, error.state, run_identity)
        write(folder / "history.json", error.state["history"])
        raise experiment.ExperimentBudgetStop(str(error)) from error
    experiment.save_fit_state(folder, state, run_identity)
    history = state["history"]
    write(folder / "history.json", history)
    experiment.history_csv(folder / "learning-curves.csv", history)
    artifacts = ["history.json", "learning-curves.csv"]
    best_epoch = state["best_epoch"]
    chosen = next(entry for entry in history if entry["epoch"] == best_epoch)
    changed = changed_count(state["best_head_state"], original)
    report = dict(status="completed", identity=run_identity, trial=name, best_epoch=best_epoch,
                  completed_epochs=history[-1]["epoch"], stop_reason=state["stopped"] or "max_epochs",
                  best_train=chosen["train"], best_dev=chosen["dev"], changed_parameters=changed,
                  hyperparameters=state["config"], recipe=dict(stage_weights=recipe.stage_weights,
                  action_cost_weight=recipe.action_cost_weight), checkpoint_files={})
    if diagnostic:
        peak = max(history, key=lambda entry: entry["train"]["best_rate"])
        grad = max((entry["max_grad_norm"] for entry in history if entry["epoch"] > 0), default=0.0)
        report.update(peak_train_hit=peak["train"]["best_rate"], peak_epoch=peak["epoch"],
                      diagnostic_rows=len(train), hit_target=peak["train"]["best_rate"] >= .95,
                      max_grad_norm=grad, optimization_checked=math.isfinite(grad) and grad > 0
                      and changed_count(state["head_state"], original) > 0)
    else:
        experiment.check_budget(deadline)
        config = resolved["config"]
        working.load_state_dict(state["best_head_state"])
        working.requires_grad_(False).eval()
        predicted = improve_fit.predict(working, dev, dev_features)
        checkpoint = experiment.save_best_checkpoint(folder, {**config, "mode": "improve_head_only"},
                                                      meta, state["best_head_state"], run_identity, best_epoch)
        checkpoint_files = {file: digest(checkpoint / file) for file in CHECKPOINT_FILES}
        if any(checkpoint_files[file] != resolved["files"]["checkpoint/" + file] for file in FILES):
            raise ValueError("Head-only training must preserve the original adapter and tokenizer")
        events.emit("official_reload", trial=name, epoch=best_epoch)
        tokenizer, reloaded, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
        actual = improve_fit.predict(reloaded.head, dev, dev_features)
        full_parity = experiment.assert_prediction_parity(predicted, actual)
        probes = experiment.stratified_indices(dev)
        native_parity = native.parity(tokenizer, reloaded, [dev[i] for i in probes], [dev_features[i] for i in probes])
        write(folder / "dev-predictions.json", actual)
        artifacts.append("dev-predictions.json")
        report.update(checkpoint_files=checkpoint_files, reload_cached_dev=full_parity,
                      reload_official_native=native_parity, screening=improve_fit.screen_metrics(dev, actual))
        del reloaded, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    report["elapsed_seconds"] = time.perf_counter() - started
    report["artifacts"] = {file: digest(folder / file) for file in artifacts}
    write(folder / "result.json", report)
    events.emit("trial_completed", trial=name, epoch=best_epoch, stop=report["stop_reason"],
                completed_epochs=report["completed_epochs"], changed_parameters=changed)
    return read_json(folder / "result.json")


def ranking(screen, name):
    return screen["R"], screen["weighted_teacher_loss"], name


def gate(screen, reference):
    """Return each predeclared condition so failure remains reviewable."""
    tolerance = 1e-12
    return dict(relative_cost_reduction=(screen["R"] <= .90 * reference["R"] + tolerance
                                        and screen["R"] < reference["R"]),
                early_cost=(screen["stages"]["early"]["mean_cost"] <= reference["stages"]["early"]["mean_cost"] + tolerance),
                middle_cost=(screen["stages"]["middle"]["mean_cost"] <= reference["stages"]["middle"]["mean_cost"] + tolerance),
                late_hit_floor=(screen["stages"]["late"]["best_rate"] >= reference["stages"]["late"]["best_rate"] - .03 - tolerance))


def candidate_record(name, checkpoint, predictions, kind, epoch, report_path, dev, reference):
    from .improve_fit import screen_metrics

    paths = (checkpoint, predictions, report_path)
    if not all(path.is_absolute() for path in paths):
        raise ValueError("Completed candidates must record absolute evidence paths")
    hashes = {file: digest(checkpoint / file) for file in CHECKPOINT_FILES}
    screen = screen_metrics(dev, read_json(predictions))
    conditions = gate(screen, reference)
    return dict(id="improve-" + name, trial=name, checkpoint=str(checkpoint), checkpoint_files=hashes,
                predictions=str(predictions), predictions_sha256=digest(predictions),
                trial_result=str(report_path), trial_result_sha256=digest(report_path),
                training_kind=kind, best_epoch=epoch, screen=screen, conditions=conditions, eligible=all(conditions.values()))


def lora_decision(out, heads, diagnostic, candidates, reference):
    source = min(heads, key=lambda report: ranking(report["screening"], report["trial"]))
    name = source["trial"]
    history = read_json(out / name / "history.json")
    recent = [entry["train"]["teacher_loss"] for entry in history if entry["epoch"] > 0][-3:]
    relative = max(0.0, 1 - min(recent) / recent[0]) if len(recent) == 3 and recent[0] else None
    has_head = any(item["eligible"] for item in candidates)
    fit_valid = all(report["optimization_checked"] for report in diagnostic) and source["changed_parameters"] > 0
    low_hit = source["best_train"]["best_rate"] < .90
    plateau = relative is not None and relative < .01
    if has_head:
        reason = "qualified_head_available"
    elif not fit_valid:
        reason = "optimization_diagnostic_failed"
    elif not low_hit:
        reason = "head_training_hit_at_least_90_percent"
    elif not plateau:
        reason = "head_training_loss_still_improving"
    else:
        reason = "eligible_for_lora_probe"
    return dict(start=reason == "eligible_for_lora_probe", reason=reason, source_trial=name,
                source_best_epoch=source["best_epoch"], source_R=source["screening"]["R"], reference_R=reference["R"],
                checks_valid=fit_valid, train_hit=source["best_train"]["best_rate"], last_three_teacher_losses=recent,
                relative_improvement_last_three=relative)


def add_lora_candidates(lora, out, candidates, dev, reference):
    if lora["status"] != "completed":
        return
    trials = lora["trials"]
    if sorted(trial["id"] for trial in trials) != ["lora", "lora-head-control"]:
        raise ValueError("A completed LoRA comparison requires the paired head control")
    for trial in trials:
        if trial["best_epoch"] == 0:
            continue
        paths = [Path(trial[name]).resolve() for name in ("checkpoint", "predictions", "result_path")]
        if any(not path.is_relative_to(out / "lora") for path in paths):
            raise ValueError("LoRA candidate evidence must stay in the comparison directory")
        checkpoint, predictions, report_path = paths
        item = candidate_record(trial["id"], checkpoint, predictions, "lora" if trial["id"] == "lora" else "head",
                                trial["best_epoch"], report_path, dev, reference)
        if item["checkpoint_files"] != trial["checkpoint_files"]:
            raise ValueError("LoRA comparison checkpoint changed after validation")
        candidates.append(item)


def selection_record(run_identity, candidates, reference):
    qualified = sorted((item for item in candidates if item["eligible"]),
                       key=lambda item: ranking(item["screen"], item["id"]))
    return dict(identity=run_identity, reference=reference, candidates=candidates,
                rank=[item["id"] for item in qualified], candidate=qualified[0] if qualified else None,
                final_test_seeds_used=0)


def verify_completed(out, old, resolved, config, deadline):
    if old["identity"] != resolved["identity"] or old["final_test_seeds_used"] != 0:
        raise ValueError("Completed improvement report identity differs")
    for relative, sha in old["artifacts"].items():
        path = (out / relative).resolve()
        if not path.is_relative_to(out) or digest(path) != sha:
            raise ValueError(f"Completed run evidence changed: {relative}")
    for name in (*DIAGNOSTICS, *TRIALS):
        if experiment.completed_trial(out / name, resolved["identity"]) is None:
            raise ValueError(f"Completed run is missing {name}")
    selection = read_json(out / "selection.json")
    if selection["identity"] != resolved["identity"]:
        raise ValueError("Completed selection has a mismatched identity")
    candidate = selection["candidate"]
    if candidate:
        from . import improve_gameplay

        result = improve_gameplay.run(config, out, candidate, out / "gameplay", deadline, resume=True)
        if result["status"] != "completed":
            raise experiment.ExperimentBudgetStop("Completed gameplay validation exceeded the available budget")
        if result["stage"] != old["stage"] or result["candidate_games"] != old["candidate_games"]:
            raise ValueError("Completed gameplay no longer matches the improvement report")
    elif old["stage"] != "no_board_candidate" or old["candidate_games"] != 0:
        raise ValueError("Completed run claims games without a selected candidate")
    return old


def execute(config, out, resolved, snapshot, rows, cache, references, indices, events, budget):
    from . import head_fit, improve_fit, native
    import torch

    run_identity = resolved["identity"]
    native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
    dev = rows["dev"]
    refs = {name: improve_fit.screen_metrics(dev, predictions) for name, predictions in references.items()}
    reference = refs["2k-kl015"]
    lock_json(out / "board-references.json", refs)
    chosen = [rows["train"][i] for i in indices]
    sample = dict(indices=indices, episode_count=len({r["episode_id"] for r in chosen}),
                  stages=dict(Counter(r["stage"] for r in chosen)), sources=dict(Counter(r["source_policy"] for r in chosen)))
    lock_json(out / "diagnostic-sample.json", sample)

    reports = {name: experiment.completed_trial(out / name, run_identity) for name in (*DIAGNOSTICS, *TRIALS)}
    if not all(reports.values()):
        features, cache_report, head, meta = cached_inputs(config, resolved, snapshot, rows, cache, events, budget.deadline)
        lock_json(out / "feature-cache.json", cache_report)
        chosen_features = [features["train"][i] for i in indices]
        for name, lr in DIAGNOSTICS.items():
            experiment.check_budget(budget.deadline)
            diag = head_fit.FitConfig(lr=lr, kl_weight=0, weight_decay=0, max_epochs=200, seed=SEED)
            reports[name] = fit_trial(name, out, resolved, head, meta, chosen, chosen_features, chosen, chosen_features,
                                      diag, improve_fit.Recipe(None, 0.0), events, budget.deadline, diagnostic=True)
        hp = head_fit.FitConfig(max_epochs=60, patience=8, improvement_threshold=.001, seed=SEED)
        for name, values in TRIALS.items():
            experiment.check_budget(budget.deadline)
            reports[name] = fit_trial(name, out, resolved, head, meta, rows["train"], features["train"], dev, features["dev"],
                                      hp, improve_fit.Recipe(*values), events, budget.deadline)
        del features, chosen_features, head, meta
        gc.collect()
        torch.cuda.empty_cache()

    diagnostic = [reports[name] for name in DIAGNOSTICS]
    heads = [reports[name] for name in TRIALS]
    if not all(item["optimization_checked"] for item in diagnostic):
        raise ValueError("The diagnostic did not verify pointer parameter updates")
    candidates = []
    for head_report in heads:
        name = head_report["trial"]
        folder = out / name
        item = candidate_record(name, folder / "checkpoint", folder / "dev-predictions.json", "head",
                                head_report["best_epoch"], folder / "result.json", dev, reference)
        if item["screen"] != head_report["screening"] or item["checkpoint_files"] != head_report["checkpoint_files"]:
            raise ValueError(f"Published head evidence changed: {name}")
        if not head_report["changed_parameters"]:
            item.update(eligible=False, reason="unchanged_head")
        candidates.append(item)
    decision = lora_decision(out, heads, diagnostic, candidates, reference)
    lock_json(out / "lora-decision.json", decision)
    events.emit("head_screening", lora_start=decision["start"], lora_reason=decision["reason"],
                R={item["id"]: item["screen"]["R"] for item in candidates}, reference_R=reference["R"])
    lora = read_json(out / "lora-result.json")
    if lora is None:
        if decision["start"]:
            from . import improve_lora

            name = decision["source_trial"]
            prior_seconds = sum(session["seconds"] for session in budget.state["sessions"] if session["phase"] == budget.phase)
            preferred = config["planning_seconds"] - prior_seconds - (time.monotonic() - budget.start)
            window = max(config["lora_planning_seconds"], preferred - config["gameplay_planning_seconds"])
            lora_out = out / "lora"
            lora = improve_lora.run(Path(config["base"]), out / name / "checkpoint", lora_out, rows["subset"],
                                    dev, improve_fit.Recipe(*TRIALS[name]), run_identity, events, budget.deadline,
                                    resume=lora_out.exists(), planning_deadline=time.time() + window)
        else:
            lora = dict(status="skipped", reason=decision["reason"], trials=[])
        if lora["status"] == "budget_stopped" and time.time() >= budget.deadline:
            raise experiment.ExperimentBudgetStop("Shared budget reached during the LoRA comparison")
        write(out / "lora-result.json", lora)
    add_lora_candidates(lora, out, candidates, dev, reference)
    selection = selection_record(run_identity, candidates, reference)
    lock_json(out / "selection.json", selection)
    candidate = selection["candidate"]
    artifacts = ["resolved-config.json", "board-references.json", "diagnostic-sample.json", "feature-cache.json",
                 "lora-decision.json", "lora-result.json", "selection.json",
                 *[str(Path(name) / "result.json") for name in (*DIAGNOSTICS, *TRIALS)]]
    if lora["status"] == "completed":
        for trial in lora["trials"]:
            for name in ("result_path", "predictions"):
                path = Path(trial[name]).resolve()
                if path.is_relative_to(out):
                    artifacts.append(str(path.relative_to(out)))
            for file in CHECKPOINT_FILES:
                path = (Path(trial["checkpoint"]) / file).resolve()
                if path.is_relative_to(out):
                    artifacts.append(str(path.relative_to(out)))
    if candidate:
        from . import improve_gameplay

        events.emit("gameplay_start", arm=candidate["id"], screening_games=30)
        gameplay_out = out / "gameplay"
        gameplay = improve_gameplay.run(config, out, candidate, gameplay_out, budget.deadline,
                                        resume=(gameplay_out / "resolved-config.json").is_file())
        if gameplay["status"] != "completed":
            events.emit("gameplay_incomplete", status="stopped", games=gameplay.get("candidate_games", 0))
            report = dict(status=gameplay["status"], stage="gameplay", selected_arm=candidate["id"],
                          candidate_games=gameplay.get("candidate_games", 0), final_test_seeds_used=0,
                          reason=gameplay.get("reason"), resume_required=True)
            write(out / "result.json", report)
            return report
        stage, games = gameplay["stage"], gameplay["candidate_games"]
        artifacts.append(str(Path("gameplay") / "result.json"))
    else:
        stage, games = "no_board_candidate", 0
    check_inputs_unchanged(resolved, snapshot)
    report = dict(status="completed", stage=stage, identity=run_identity, train_rows=len(rows["train"]),
                  dev_rows=len(dev), diagnostics=diagnostic, trials=heads, board_references=refs,
                  lora_decision=decision, lora=lora, selection=selection,
                  selected_arm=candidate["id"] if candidate else None, candidate_games=games,
                  final_test_seeds_used=0, artifacts={name: digest(out / name) for name in artifacts})
    write(out / "result.json", report)
    events.emit("completed", status="completed", stage=stage, games=games, selected_arm=report["selected_arm"])
    return report


def run(config_path, out, resume=False):
    config = load_config(config_path)
    out = Path(out).resolve()
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / "resolved-config.json").is_file():
        raise ValueError("--resume requires an initialized improvement run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    phase = "improve:" + identity(str(out))[:12]
    with RunLock(out), Budget(Path(config["preparation"]), phase, 16 * 3600) as budget:
        events = experiment.Events(out)
        path = out / "result.json"
        old = read_json(path)
        completed = old is not None and old["status"] == "completed"
        try:
            resolved, snapshot, rows, cache, references, indices = resolve_inputs(config)
            lock_json(out / "resolved-config.json", resolved)
            if completed:
                return verify_completed(out, old, resolved, config, budget.deadline)
            events.emit("inputs_verified", train_rows=len(rows["train"]), dev_rows=len(rows["dev"]))
            experiment.check_budget(budget.deadline)
            return execute(config, out, resolved, snapshot, rows, cache, references, indices, events, budget)
        except experiment.ExperimentBudgetStop as error:
            report = dict(status="verification_budget_stopped" if completed else "budget_stopped",
                          reason=str(error), final_test_seeds_used=0, resume_required=True)
            if not completed:
                write(path, report)
                events.emit("budget_stop", status="stopped")
            return report
        except BaseException as error:
            if not completed:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise

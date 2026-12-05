"""Config-driven, resumable head experiments on verified prepared datasets.

All native/torch imports are lazy. Historical smoke/stock commands are untouched.
"""
import copy
from datetime import datetime, timezone
import io
import inspect
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

from .assets import FILES, ORIGINAL_DIGESTS
from .data import digest, read, write
from .preparation import Budget, RunLock, identity, load_plan

PATH_KEYS = ("data", "preparation", "base", "checkpoint", "feature_cache")
CONFIG_KEYS = {"schema_version", "mode", *PATH_KEYS, "train_file", "device", "threads", "seed",
               "batch_size", "max_epochs", "patience", "relative_min_delta", "weight_decay",
               "grad_clip", "max_runtime_seconds", "trials"}


class ExperimentBudgetStop(RuntimeError):
    pass


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(config) != CONFIG_KEYS or config["schema_version"] != 1:
        raise ValueError("Expected the complete experiment config schema v1")
    if config["mode"] != "frozen_encoder_head_only" or config["device"] not in ("cpu", "cuda"):
        raise ValueError("Only explicit CPU/CUDA FP32 head-only experiments are supported")
    for name in PATH_KEYS:
        if not isinstance(config[name], str) or not config[name]:
            raise ValueError("Missing path: " + name)
        config[name] = str(Path(config[name]).resolve())
    if config["train_file"] not in ("train-2000.jsonl", "train.jsonl"):
        raise ValueError("Select the locked training subset or the full prepared training file")
    for name in ("threads", "batch_size", "max_epochs", "patience"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name in ("relative_min_delta", "weight_decay", "grad_clip", "max_runtime_seconds"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid numeric configuration: " + name)
    if not 0 <= config["relative_min_delta"] < 1 or config["grad_clip"] == 0 or config["max_runtime_seconds"] == 0:
        raise ValueError("Invalid early-stop, clipping, or runtime limit")
    if not isinstance(config["trials"], list) or not config["trials"]:
        raise ValueError("At least one trial is required")
    names = set()
    for trial in config["trials"]:
        if set(trial) != {"id", "learning_rate", "kl_weight"}:
            raise ValueError("Invalid trial schema")
        name = trial["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name) or name in names:
            raise ValueError("Trial IDs must be unique safe directory names")
        names.add(name)
        for key in ("learning_rate", "kl_weight"):
            value = trial[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid trial hyperparameter: " + key)
        if trial["learning_rate"] == 0:
            raise ValueError("learning_rate must be positive")
    return config


def subset_indices(master, subset):
    positions = {(row["episode_id"], row["ply"]): index for index, row in enumerate(master)}
    if len(positions) != len(master):
        raise ValueError("Duplicate master training IDs")
    indices = []
    for row in subset:
        key = (row["episode_id"], row["ply"])
        if key not in positions or master[positions[key]] != row:
            raise ValueError("Training subset is not an exact subset of the prepared master")
        indices.append(positions[key])
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate training subset row")
    return indices


def stratified_indices(rows, maximum=32):
    groups = {}
    for index, row in enumerate(rows):
        key = (row.get("stage"), row.get("source_policy"), len(row["valid_moves"]), row.get("max_tile"))
        groups.setdefault(key, []).append(index)
    chosen = []
    for group in sorted(groups, key=str):
        values = groups[group]
        chosen.append(values[len(values) // 2])
    if len(chosen) > maximum:
        chosen = [chosen[(i * len(chosen)) // maximum] for i in range(maximum)]
    for index in range(len(rows)):
        if len(chosen) >= min(maximum, len(rows)):
            break
        if index not in chosen:
            chosen.append(index)
    return chosen


class Events:
    def __init__(self, out):
        self.out = out
        self.start = time.monotonic()

    def emit(self, phase, status="running", **fields):
        row = dict(timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                   phase=phase, status=status, elapsed_seconds=round(time.monotonic() - self.start, 3), **fields)
        with (self.out / "progress.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        write(self.out / "status.json", row)
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def check_budget(deadline):
    if time.time() >= deadline:
        raise ExperimentBudgetStop("Computation budget reached; resume explicitly to use remaining shared budget")


def frozen_identity(base, checkpoint):
    from .feature_cache import frozen_inputs
    snapshot = frozen_inputs(base, checkpoint)
    hashes = {name: digest(value[0]) for name, value in snapshot.items()}
    return snapshot, hashes


def resolve_inputs(config, out, resume):
    from .prepared_data import verify_dataset
    data_root = Path(config["data"])
    prep = Path(config["preparation"])
    load_plan(prep)
    verification = verify_dataset(data_root, prep)
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "ready" or not verification["passed"]:
        raise ValueError("Training requires a verified ready dataset")
    master = read(data_root / "train.jsonl")
    train = read(data_root / config["train_file"])
    dev = read(data_root / "dev.jsonl")
    indices = subset_indices(master, train)
    snapshot, files = frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    files["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    # This initial parameter search starts from the official pointer, not the old stock run.
    if files["checkpoint/head.pt"] != ORIGINAL_DIGESTS["head.pt"]:
        raise ValueError("Round-one head experiments require the pinned official initial head")
    from .preparation import runtime_identity
    code = {name: digest(Path(__file__).with_name(name)) for name in
            ("experiment.py", "head_fit.py", "native.py", "feature_cache.py", "prepared_data.py")}
    resolved = dict(config=config, files=files, runtime=runtime_identity(), implementation_sha256=code,
        data_manifest_sha256=digest(data_root / "manifest.json"),
        preparation_plan_sha256=digest(prep / "plan.json"), data_files=manifest["files"],
        rows=dict(master_train=len(master), train=len(train), dev=len(dev)),
        subset_indices_sha256=identity(indices), feature_dtype="fp32", training_scope="pointer_head_only")
    resolved["identity"] = identity(resolved)
    path = out / "resolved-config.json"
    if resume:
        if json.loads(path.read_text(encoding="utf-8")) != resolved:
            raise ValueError("Experiment inputs, implementation, or runtime changed; use a new output directory")
    else:
        write(path, resolved)
    return resolved, snapshot, master, train, dev, indices


def official_features(tok, model, rows):
    """Capture the exact FP32 head inputs used by official serving inference.

    Qwen3.5's cached-prefix serving path and full-row training encoder have
    slightly different rounding. A trained head can amplify that difference.
    The hook observes inputs only; it never replaces model outputs or weights.
    """
    import torch
    from . import native
    if model.training or model.head.training:
        raise ValueError("Official feature extraction requires evaluation mode")
    captured = []
    def capture(_head, args):
        if len(args) != 2:
            raise ValueError("Unexpected official pointer input signature")
        captured.append(tuple(tensor.detach().clone() for tensor in args))
    handle = model.head.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            for row in rows:
                before = len(captured)
                probabilities = model.probs(native.record(tok, model, row))
                if len(captured) != before + 1 or len(probabilities) != 1:
                    raise ValueError("Expected exactly one official pointer call per board")
                q, k = captured[-1]
                if q.ndim != 1 or k.shape != (len(row["valid_moves"]), q.shape[0]):
                    raise ValueError("Official head feature dimensions differ from legal options")
    finally:
        handle.remove()
    return captured


def features_for_split(config, resolved, snapshot, tok, model, meta, rows_by_split, name, events, deadline):
    import torch
    from . import feature_cache, native
    lock = {"splits": {split: {"sha256": resolved["data_files"][split + ".jsonl"]}
                       for split in ("train", "dev")}}
    encoder = native._encoding_identity(tok, model, meta, config["device"])
    encoder["experiment_extraction"] = dict(mode="official_probs_head_inputs", batch_size=1,
                                             source=inspect.getsource(official_features))
    master_key = feature_cache.cache_key(snapshot, lock, rows_by_split, encoder)
    if snapshot != feature_cache.frozen_inputs(Path(config["base"]), Path(config["checkpoint"])):
        raise ValueError("Frozen inputs changed while encoding")
    rows = rows_by_split[name]
    result, chunks = [], []
    hidden_size = model.lm.config.hidden_size
    start = time.perf_counter()
    for offset in range(0, len(rows), 512):
        check_budget(deadline)
        chunk = rows[offset:offset+512]
        key = identity(dict(master=master_key, split=name, offset=offset, count=len(chunk), format=1))
        path = Path(config["feature_cache"]) / master_key / f"{name}-{offset:05d}.features"
        counts = [len(row["valid_moves"]) for row in chunk]
        features, reason = feature_cache.read_features(path, key, counts, hidden_size, config["device"])
        status = "hit" if features is not None else "miss"
        if features is None:
            features = []
            for begin in range(0, len(chunk), 8):
                check_budget(deadline)
                batch = official_features(tok, model, chunk[begin:begin+8])
                if not all(q.dtype == k.dtype == torch.float32 and torch.isfinite(q).all() and torch.isfinite(k).all()
                           for q, k in batch):
                    raise ValueError("Invalid FP32 encoding")
                features.extend(batch)
                if len(features) % 64 == 0 or len(features) == len(chunk):
                    events.emit(name + "_encoding", step=offset+len(features), total=len(rows), cache="miss")
            feature_cache.write_features(path, key, features, counts, hidden_size)
            loaded, error = feature_cache.read_features(path, key, counts, hidden_size, config["device"])
            if error or not torch.equal(torch.stack([q for q, _ in features]), torch.stack([q for q, _ in loaded])) or not torch.equal(
                    torch.cat([k for _, k in features]), torch.cat([k for _, k in loaded])):
                raise ValueError("Cold/warm feature cache round-trip mismatch")
            features = loaded
        result.extend(features)
        chunks.append(dict(offset=offset, rows=len(chunk), key=key, path=str(path), status=status, reason=reason,
                           file_sha256=digest(path), round_trip_verified=status == "miss"))
        events.emit(name + "_encoding", step=len(result), total=len(rows), cache=status)
    sample = stratified_indices(rows)
    check_budget(deadline)
    parity = native.parity(tok, model, [rows[i] for i in sample], [result[i] for i in sample])
    if config["device"] == "cuda":
        torch.cuda.synchronize()
    info = dict(master_key=master_key, split=name, rows=len(rows), chunks=chunks, parity=parity,
                elapsed_seconds=time.perf_counter() - start, encoder=encoder)
    return result, info


def save_fit_state(trial, state, run_identity):
    """Versioned state plus an atomic pointer: a crash cannot orphan the last good epoch."""
    import torch
    folder = trial / "states"
    folder.mkdir(exist_ok=True)
    path = folder / (uuid.uuid4().hex + ".pt")
    buffer = io.BytesIO()
    torch.save(dict(identity=run_identity, state=state), buffer)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(path)
    write(trial / "state.json", dict(file=str(path.relative_to(trial)), sha256=digest(path), identity=run_identity))


def load_fit_state(trial, run_identity):
    import torch
    path = trial / "state.json"
    if not path.exists():
        return None
    pointer = json.loads(path.read_text())
    tensor_path = (trial / pointer["file"]).resolve()
    if not tensor_path.is_relative_to((trial / "states").resolve()):
        raise ValueError("State pointer escapes the experiment state directory")
    if pointer["identity"] != run_identity or digest(tensor_path) != pointer["sha256"]:
        raise ValueError("Training-state identity or checksum mismatch")
    payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
    if payload["identity"] != run_identity:
        raise ValueError("Training-state input identity mismatch")
    return payload["state"]


def save_best_checkpoint(trial, config, metadata, best_head, run_identity, best_epoch):
    import shutil
    checkpoint = trial / "checkpoint"
    temporary = trial / (".checkpoint-" + uuid.uuid4().hex)
    temporary.mkdir()
    for name in FILES:
        shutil.copyfile(Path(config["checkpoint"]) / name, temporary / name)
    from kev.checkpoint import write_meta
    meta = copy.deepcopy(metadata)
    meta.head = {name: tensor.detach().cpu().clone() for name, tensor in best_head.items()}
    meta.temperature = 1.0
    meta.extra = {**meta.extra, "kev2048_experiment": dict(identity=run_identity, best_epoch=best_epoch,
                  initialization_head_sha256=digest(Path(config["checkpoint"]) / "head.pt"), mode=config["mode"])}
    write_meta(str(temporary), meta)
    if checkpoint.exists():
        # A completed trial is handled before this call; preserve incomplete publication.
        quarantine = trial / "incomplete"
        quarantine.mkdir(exist_ok=True)
        checkpoint.rename(quarantine / ("checkpoint-" + uuid.uuid4().hex))
    temporary.rename(checkpoint)
    return checkpoint


def assert_prediction_parity(expected, actual):
    if len(expected) != len(actual):
        raise ValueError("Reload prediction count differs")
    maximum = 0.0
    for left, right in zip(expected, actual, strict=True):
        if left["predicted"] != right["predicted"] or len(left["probabilities"]) != len(right["probabilities"]):
            raise ValueError("Reload changed legal argmax or option count")
        if not left["probabilities"] or not all(math.isfinite(value) for value in
                (*left["probabilities"], *right["probabilities"])):
            raise ValueError("Reload returned nonfinite or empty probabilities")
        error = max(abs(a - b) for a, b in zip(left["probabilities"], right["probabilities"], strict=True))
        if not math.isfinite(error) or error > 1e-5:
            raise ValueError("Reload probability error exceeds 1e-5")
        maximum = max(maximum, error)
    return dict(rows=len(expected), max_abs_probability_error=maximum, argmax_equal=True)


def history_csv(path, history):
    import csv
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_teacher_loss", "dev_teacher_loss", "train_total_loss", "dev_total_loss",
                         "train_best_rate", "dev_best_rate", "significant_improvement", "best"))
        for entry in history:
            train = entry.get("train") or {}
            dev = entry["dev"]
            writer.writerow((entry["epoch"], train.get("teacher_loss"), dev["teacher_loss"], train.get("total_loss"),
                dev["total_loss"], train.get("best_rate"), dev["best_rate"], entry["significant_improvement"], entry["best"]))


def completed_trial(path, run_identity):
    report_path = path / "result.json"
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text())
    if report.get("identity") != run_identity or report.get("status") != "completed":
        raise ValueError("Invalid completed trial identity/status")
    for name, sha in report["checkpoint_files"].items():
        if digest(path / "checkpoint" / name) != sha:
            raise ValueError("Completed checkpoint was modified")
    for name, sha in report["artifacts"].items():
        if digest(path / name) != sha:
            raise ValueError("Completed trial evidence was modified: " + name)
    return report


def run(config_path, out, resume=False):
    config = load_config(config_path)
    out = Path(out).resolve()
    if resume:
        if not (out / "resolved-config.json").is_file():
            raise ValueError("--resume requires an initialized experiment")
    else:
        out.mkdir(parents=True, exist_ok=False)
    # Locks cover initialization, checkpoint publication, and the shared budget.
    with RunLock(out), Budget(Path(config["preparation"]), "head_experiment", config["max_runtime_seconds"]) as budget:
        events = Events(out)
        events.emit("verify_data")
        try:
            return execute(config, out, resume, events, budget.deadline)
        except ExperimentBudgetStop as error:
            report = dict(status="budget_stopped", reason=str(error), resume_required=True)
            write(out / "result.json", report)
            events.emit("budget_stop", status="stopped")
            return report
        except BaseException as error:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:400])
            raise


def execute(config, out, resume, events, deadline):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from . import native, head_fit, feature_cache
    import torch
    from types import SimpleNamespace
    resolved, snapshot, master, train, dev, indices = resolve_inputs(config, out, resume)
    run_identity = resolved["identity"]
    check_budget(deadline)
    native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
    if resume and (out / "result.json").exists():
        old = json.loads((out / "result.json").read_text())
        if old.get("status") == "completed":
            for trial in config["trials"]:
                if completed_trial(out / trial["id"], run_identity) is None:
                    raise ValueError("Experiment summary claims a missing completed trial")
            events.emit("completed", status="completed", resumed=True)
            return old
    events.emit("loading_model")
    tok, model, meta = native.local_model(Path(config["base"]), Path(config["checkpoint"]), config["device"])
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Initial encoder and head must be frozen")
    initial_tensors = {name: tensor.detach().cpu().clone() for name, tensor in model.head.state_dict().items()}
    if float(model.head.temperature) != 1.0:
        raise ValueError("Experiment requires uncalibrated temperature 1.0")
    rows_by_split = dict(train=master, dev=dev)
    master_features, train_cache = features_for_split(config, resolved, snapshot, tok, model, meta,
        rows_by_split, "train", events, deadline)
    dev_features, dev_cache = features_for_split(config, resolved, snapshot, tok, model, meta,
        rows_by_split, "dev", events, deadline)
    train_features = [master_features[index] for index in indices]
    cache_report = dict(train=train_cache, dev=dev_cache, subset_rows=len(indices), subset_reencoded=False)
    write(out / "feature-cache.json", cache_report)
    baseline_refs = head_fit._frozen_reference(model.head, dev_features)
    baseline_metrics, baseline_predictions = head_fit.evaluate_head(model.head, dev, dev_features,
        references=baseline_refs, kl_weight=0)
    write(out / "baseline-dev.json", dict(metrics=baseline_metrics, predictions=baseline_predictions))
    reports = []
    for trial_config in config["trials"]:
        check_budget(deadline)
        trial = out / trial_config["id"]
        trial.mkdir(exist_ok=True)
        prior = completed_trial(trial, run_identity)
        if prior is not None:
            reports.append(prior)
            continue
        state = load_fit_state(trial, run_identity)
        fit_config = head_fit.FitConfig(lr=trial_config["learning_rate"], kl_weight=trial_config["kl_weight"],
            weight_decay=config["weight_decay"], grad_clip=config["grad_clip"], batch_size=config["batch_size"],
            max_epochs=config["max_epochs"], seed=config["seed"], improvement_threshold=config["relative_min_delta"],
            patience=config["patience"])
        trial_events = Events(trial)
        def checkpoint_epoch(new_state):
            save_fit_state(trial, new_state, run_identity)
            write(trial / "history.json", new_state["history"])
            entry = new_state["history"][-1]
            fields = dict(trial=trial_config["id"], epoch=entry["epoch"], epochs=config["max_epochs"],
                loss=entry["dev"]["teacher_loss"], train_loss=(entry.get("train") or {}).get("teacher_loss"),
                best_dev_teacher_loss=new_state["best_dev_teacher_loss"],
                dev_best_rate=entry["dev"]["best_rate"], stale_epochs=new_state["significant_stale_epochs"])
            events.emit("head_fit", **fields)
            trial_events.emit("head_fit", **fields)
        working = copy.deepcopy(model.head).requires_grad_(True)
        events.emit("head_fit", trial=trial_config["id"], epoch=(state["next_epoch"] - 1) if state else 0,
                    epochs=config["max_epochs"])
        started = time.perf_counter()
        try:
            state, fit_report = head_fit.fit_head(working, train, train_features, dev, dev_features,
                config=fit_config, state=state, on_epoch=checkpoint_epoch, deadline=deadline)
        except head_fit.BudgetStop as error:
            save_fit_state(trial, error.state, run_identity)
            write(trial / "history.json", error.state["history"])
            raise ExperimentBudgetStop(str(error)) from error
        save_fit_state(trial, state, run_identity)
        history = state["history"]
        write(trial / "history.json", history)
        history_csv(trial / "learning-curves.csv", history)
        best_entry = min(history, key=lambda row: row["dev"]["teacher_loss"])
        best_epoch = best_entry["epoch"]
        head_fit.load_best_head(working, state)
        working.requires_grad_(False).eval()
        changed = {name: int((tensor.detach().cpu() != initial_tensors[name]).sum())
                   for name, tensor in working.state_dict().items()}
        candidate_metrics, candidate_predictions = head_fit.evaluate_head(working, dev, dev_features,
            references=baseline_refs, kl_weight=trial_config["kl_weight"])
        if abs(candidate_metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
            raise ValueError("Restored best head disagrees with selected development loss")
        check_budget(deadline)
        events.emit("checkpoint_save", trial=trial_config["id"], epoch=best_epoch)
        checkpoint = save_best_checkpoint(trial, config, meta, state["best_head_state"], run_identity, best_epoch)
        checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
        events.emit("official_reload", trial=trial_config["id"])
        check_budget(deadline)
        reloaded_tokenizer, reloaded, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
        loaded_metrics, loaded_predictions = head_fit.evaluate_head(reloaded.head, dev, dev_features,
            references=baseline_refs, kl_weight=trial_config["kl_weight"])
        reload_full = assert_prediction_parity(candidate_predictions, loaded_predictions)
        sample = stratified_indices(dev)
        check_budget(deadline)
        reload_native = native.parity(reloaded_tokenizer, reloaded, [dev[i] for i in sample], [dev_features[i] for i in sample])
        # Recheck cached predictions against the official single-board pointer.
        direct = []
        with torch.no_grad():
            for row, (q, k) in zip(dev, dev_features, strict=True):
                probabilities = reloaded.head(q, k).softmax(-1).cpu().tolist()
                direct.append(dict(predicted=row["valid_moves"][max(range(len(probabilities)), key=probabilities.__getitem__)],
                                   probabilities=probabilities))
        packed_parity = assert_prediction_parity(loaded_predictions, direct)
        if not all(torch.equal(value, model.head.state_dict()[name].cpu()) for name, value in initial_tensors.items()):
            raise ValueError("Initial frozen pointer was mutated")
        if snapshot != feature_cache.frozen_inputs(Path(config["base"]), Path(config["checkpoint"])):
            raise ValueError("Frozen encoder input files changed during training")
        write(trial / "dev-predictions.json", loaded_predictions)
        check_budget(deadline)
        report = dict(status="completed", identity=run_identity, trial=trial_config["id"],
            hyperparameters=state["config"], train_rows=len(train), dev_rows=len(dev),
            completed_epochs=history[-1]["epoch"], best_epoch=best_epoch,
            stop_reason=state.get("stopped") or "max_epochs", best_dev_teacher_loss=state["best_dev_teacher_loss"],
            baseline_dev=baseline_metrics, candidate_dev=candidate_metrics, best_train=best_entry.get("train"),
            changed_parameters=changed, baseline_fallback=best_epoch == 0, checkpoint_files=checkpoint_files,
            reload_cached_dev=reload_full, reload_official_native=reload_native, cached_head_parity=packed_parity,
            evaluation_arithmetic="official_single_board_forward",
            final_head_sha256=checkpoint_files["head.pt"], elapsed_seconds=time.perf_counter() - started,
            original_initial_head_sha256=resolved["files"]["checkpoint/head.pt"],
            artifacts={name: digest(trial / name) for name in ("history.json", "learning-curves.csv", "dev-predictions.json")})
        write(trial / "result.json", report)
        reports.append(report)
        trial_events.emit("completed", status="completed", epoch=best_epoch, loss=candidate_metrics["teacher_loss"])
        events.emit("trial_completed", trial=trial_config["id"], epoch=best_epoch, loss=candidate_metrics["teacher_loss"])
        del working, reloaded, reloaded_tokenizer
        import gc
        gc.collect()
        if config["device"] == "cuda":
            torch.cuda.empty_cache()
    order = sorted(reports, key=lambda report: (report["best_dev_teacher_loss"], report["trial"]))
    check_budget(deadline)
    report = dict(status="completed", identity=run_identity, train_rows=len(train), dev_rows=len(dev),
        encoder_train_cache_rows=len(master), model_scope=config["mode"], trials=reports,
        ranked_by_dev_teacher_loss=[row["trial"] for row in order],
        finalists=[dict(trial=row["trial"], checkpoint=str(out / row["trial"] / "checkpoint"),
                        best_epoch=row["best_epoch"], dev_teacher_loss=row["best_dev_teacher_loss"])
                    for row in order[:2]],
        selection_scope="board-development screening only; gameplay selection has not run",
        final_test_seeds_used=0, gameplay_dev_seeds_used=0,
        data_manifest_sha256=resolved["data_manifest_sha256"], feature_cache=cache_report)
    write(out / "result.json", report)
    events.emit("completed", status="completed", total=len(reports), step=len(reports))
    return report

"""Round 10 pure-teacher KL-zero training and independent panel scoring."""

from __future__ import annotations

from dataclasses import asdict
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from . import experiment, feature_cache, head_fit, improve, improve_fit, round8_inputs
from .assets import FILES
from .data import digest, read, write
from .preparation import identity


TRAIN_ROWS = 4000
DEV_ROWS = 2000
PANEL_ROWS = 1000
SHARD_ROWS = 512
SEED = 96730100
FIXED_NATIVE_ROWS = 32


class Round10Error(ValueError):
    """Invalid round10 input, feature cache, or sealed evidence."""


class Round10BudgetStop(experiment.ExperimentBudgetStop):
    """The current arm stopped at its last complete epoch."""

    def __init__(self, state: Mapping[str, Any]):
        super().__init__("round10 budget expired; resume the pure-teacher arm")
        self.state = dict(state)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _json_hash(value: Any) -> str:
    try:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise Round10Error("round10 identity data must be JSON serializable") from error
    return hashlib.sha256(payload).hexdigest()


def _rows_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    return _json_hash(list(rows))


def _state_hash(state: Mapping[str, torch.Tensor]) -> str:
    stream = io.BytesIO()
    torch.save({key: value.detach().cpu() for key, value in sorted(state.items())}, stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _features_hash(features: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> str:
    stream = io.BytesIO()
    torch.save([(query.detach().cpu(), options.detach().cpu()) for query, options in features], stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _stable_manifest(value: Any) -> Any:
    """Remove only transient cache-hit markers before comparing a manifest."""
    if isinstance(value, dict):
        return {key: _stable_manifest(item) for key, item in value.items() if key != "status"}
    if isinstance(value, list):
        return [_stable_manifest(item) for item in value]
    return value


def _validate_rows_features(rows: Sequence[Mapping[str, Any]], features: Sequence[Any], name: str,
                            device: torch.device | None = None) -> None:
    try:
        head_fit._validate_inputs(rows, features, name)
    except head_fit.FitError as error:
        raise Round10Error(str(error)) from error
    width = None
    for index, (query, options) in enumerate(features):
        if query.dtype != torch.float32 or options.dtype != torch.float32:
            raise Round10Error(f"{name}[{index}] features must be FP32")
        if device is not None and (query.device != device or options.device != device):
            raise Round10Error(f"{name}[{index}] features must be on the head device")
        width = int(query.shape[0]) if width is None else width
        if int(query.shape[0]) != width:
            raise Round10Error(f"{name} query widths differ")


def _row_match_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    board = row.get("board")
    if board is None:
        raise Round10Error("round10 rows need board values for feature reuse")
    return (json.dumps(board, separators=(",", ":")), tuple(row["valid_moves"]), row.get("action"))


def _load_official(config: Mapping[str, Any]):
    from . import native

    return native.local_model(Path(config["base"]), Path(config["checkpoint"]), config["device"])


def _encode_single(tokenizer: Any, model: Any, row: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    values = experiment.official_features(tokenizer, model, [row])
    if len(values) != 1:
        raise Round10Error("official single-board encoding returned the wrong row count")
    query, options = values[0]
    if (query.dtype != torch.float32 or options.dtype != torch.float32
            or not torch.isfinite(query).all() or not torch.isfinite(options).all()):
        raise Round10Error("official single-board encoding is not finite FP32")
    return query, options


def _source_mapping(rows: Sequence[Mapping[str, Any]], source_rows: Sequence[Mapping[str, Any]],
                    source_features: Sequence[Any]) -> list[Any | None]:
    positions: dict[tuple[Any, ...], list[int]] = {}
    for index, row in enumerate(source_rows):
        positions.setdefault(_row_match_key(row), []).append(index)
    mapping: list[Any | None] = []
    for row in rows:
        choices = positions.get(_row_match_key(row), [])
        mapping.append(source_features[choices.pop(0)] if choices else None)
    return mapping


def _materialize_split(out: Path, split: str, rows: Sequence[Mapping[str, Any]],
                       reused: Sequence[Any | None], config: Mapping[str, Any],
                       tokenizer: Any, model: Any, deadline: float | None) -> tuple[list[Any], dict[str, Any]]:
    if len(rows) != len(reused):
        raise Round10Error(f"{split} feature reuse mapping does not align")
    root = out / "features"
    root.mkdir(parents=True, exist_ok=True)
    model_width = None
    if model is not None:
        model_width = getattr(getattr(getattr(model, "lm", None), "config", None), "hidden_size", None)
        head_width = getattr(getattr(getattr(model, "head", None), "q", None), "in_features", None)
        if model_width is not None and head_width is not None and int(model_width) != int(head_width):
            raise Round10Error("official model and pointer head feature widths differ")
        if model_width is None:
            model_width = head_width
    width = (int(model_width) if model_width is not None else
             next((int(value[0].shape[0]) for value in reused if value is not None), None))
    if width is None:
        raise Round10Error(f"{split} has no feature width")
    all_features: list[Any] = []
    shards: list[dict[str, Any]] = []
    for offset in range(0, len(rows), SHARD_ROWS):
        if deadline is not None:
            experiment.check_budget(deadline)
        batch_rows = list(rows[offset:offset + SHARD_ROWS])
        counts = [len(row["valid_moves"]) for row in batch_rows]
        key = identity(dict(schema_version=1, split=split, offset=offset,
                            rows_sha256=_rows_hash(batch_rows), rows=len(batch_rows)))
        path = root / f"{split}-{offset:05d}.features"
        values, error = feature_cache.read_features(path, key, counts, width, config["device"])
        status = "hit" if values is not None else "miss"
        if values is None:
            values = []
            for row, old in zip(batch_rows, reused[offset:offset + len(batch_rows)], strict=True):
                if old is None:
                    if deadline is not None:
                        experiment.check_budget(deadline)
                    values.append(_encode_single(tokenizer, model, row))
                else:
                    values.append(old)
            if any(q.dtype != torch.float32 or k.dtype != torch.float32
                   or not torch.isfinite(q).all() or not torch.isfinite(k).all() for q, k in values):
                raise Round10Error(f"{split} generated nonfinite/non-FP32 features")
            feature_cache.write_features(path, key, values, counts, width)
            loaded, read_error = feature_cache.read_features(path, key, counts, width, config["device"])
            if read_error or loaded is None:
                raise Round10Error(f"{split} feature round-trip failed: {read_error}")
            if any(not torch.equal(left[0], right[0]) or not torch.equal(left[1], right[1])
                   for left, right in zip(values, loaded, strict=True)):
                raise Round10Error(f"{split} feature round-trip changed tensor values")
            values = loaded
        all_features.extend(values)
        # ``status`` is intentionally not sealed: a resumable rerun changes a
        # cold miss into a cache hit while the bytes/key/digest remain equal.
        shards.append(dict(offset=offset, rows=len(batch_rows), key=key, path=str(path.resolve()),
                           file_sha256=digest(path)))
    if len(all_features) != len(rows):
        raise Round10Error(f"{split} feature shards do not cover all rows")
    return all_features, dict(rows=len(rows), rows_sha256=_rows_hash(rows),
                              features_sha256=_features_hash(all_features), shards=shards)


def _read_cached_split(out: Path, split: str, rows: Sequence[Mapping[str, Any]],
                       manifest: Mapping[str, Any], device: str) -> list[Any]:
    info = manifest["splits"][split]
    values: list[Any] = []
    for shard in info["shards"]:
        offset = len(values)
        batch = rows[offset:offset + shard["rows"]]
        path = Path(shard["path"]).resolve()
        if (not path.is_relative_to((out / "features").resolve())
                or shard["offset"] != offset or shard["rows"] != len(batch)
                or digest(path) != shard["file_sha256"]):
            raise Round10Error(f"sealed {split} feature shard changed: {path}")
        loaded, error = feature_cache.read_features(path, shard["key"],
                                                    [len(row["valid_moves"]) for row in batch],
                                                    manifest["hidden_size"], device)
        if error or loaded is None:
            raise Round10Error(f"cannot read sealed {split} feature shard: {error}")
        values.extend(loaded)
    if len(values) != len(rows) or _features_hash(values) != info["features_sha256"]:
        raise Round10Error(f"sealed {split} feature digest differs")
    return values


def _load_training_features(out: Path, resolved: Mapping[str, Any], config: Mapping[str, Any],
                            train: Sequence[Mapping[str, Any]], dev: Sequence[Mapping[str, Any]],
                            panel: Sequence[Mapping[str, Any]], events: Any,
                            deadline: float | None) -> tuple[list[Any], list[Any], list[Any], dict[str, Any]]:
    source = Path(resolved["source_run"])
    source_train_path = source / "data" / "train-4000.jsonl"
    if not source_train_path.is_file():
        source_train_path = source / "data" / "train.jsonl"
    # Round 7 stores its nested training panels under ``source/data`` but the
    # fixed early-stopping split remains the verified preparation dataset.
    source_dev_path = Path(config["data"]) / "dev.jsonl"
    source_train = read(source_train_path)
    source_dev = read(source_dev_path)
    if len(source_train) < len(train) or len(source_dev) != len(dev):
        raise Round10Error("source round7 rows do not cover round10 train/dev inputs")
    loaded = round8_inputs.load_features(source, config, config["device"], deadline)
    source_train_features, source_dev_features = loaded[2], loaded[3]
    source_train_features = source_train_features[:len(source_train)]
    if len(source_train_features) != len(source_train):
        raise Round10Error("source round7 train features do not align")
    train_reused = _source_mapping(train, source_train, source_train_features)
    dev_reused = _source_mapping(dev, source_dev, source_dev_features)
    panel_reused = _source_mapping(panel, source_train + source_dev,
                                   list(source_train_features) + list(source_dev_features))
    tokenizer = model = None
    if any(value is None for values in (train_reused, dev_reused, panel_reused) for value in values):
        tokenizer, model, _meta = _load_official(config)
        if any(parameter.requires_grad for parameter in model.parameters()) or model.head.temperature != 1.0:
            raise Round10Error("round10 feature encoding requires a frozen official model")
    train_features, train_info = _materialize_split(out, "train", train, train_reused,
                                                    config, tokenizer, model, deadline)
    dev_features, dev_info = _materialize_split(out, "dev", dev, dev_reused,
                                                config, tokenizer, model, deadline)
    panel_features, panel_info = _materialize_split(out, "panel", panel, panel_reused,
                                                    config, tokenizer, model, deadline)
    if model is not None:
        del tokenizer, model
    hidden_size = int(train_features[0][0].shape[0])
    manifest = dict(schema_version=1, identity=resolved["identity"], hidden_size=hidden_size,
                    source_run=str(source), splits=dict(train=train_info, dev=dev_info, panel=panel_info),
                    data_files={"train.jsonl": digest(out / "data" / "train.jsonl"),
                                "panel.jsonl": digest(out / "data" / "panel.jsonl"),
                                "dev.jsonl": digest(Path(config["data"]) / "dev.jsonl")},
                    reused_rows=dict(train=sum(value is not None for value in train_reused),
                                     dev=sum(value is not None for value in dev_reused),
                                     panel=sum(value is not None for value in panel_reused)),
                    encoding="official_single_board_fp32_for_difference", max_encode_batch=1)
    manifest_path = out / "features" / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Older interrupted attempts may have included a transient cache-hit
        # marker.  It is not part of the sealed identity or feature bytes.
        if _stable_manifest(old) != _stable_manifest(manifest):
            raise Round10Error("round10 feature manifest changed")
    else:
        _atomic_json(manifest_path, manifest)
    return train_features, dev_features, panel_features, manifest


def _initial_metric_view(metrics: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("teacher_loss", "best_hits", "best_rate", "raw_teacher_regret", "n", "slices")
    return {key: metrics[key] for key in keys}


def _check_initial_metrics(current: Mapping[str, Any], baseline: Mapping[str, Any]) -> None:
    if _initial_metric_view(current["dev"]) != _initial_metric_view(baseline["dev"]):
        raise Round10Error("round10 epoch0 dev teacher metrics differ from KL-zero baseline")


def _panel_summary(rows: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    screen = improve_fit.screen_metrics(rows, predictions)
    costs = []
    hits = 0
    for row, prediction in zip(rows, predictions, strict=True):
        move = prediction["predicted"]
        costs.append(float(improve_fit.action_costs(row)[row["valid_moves"].index(move)]))
        hits += int(move in row["best_actions"])
    return dict(R=screen["R"], weighted_teacher_loss=screen["weighted_teacher_loss"],
                best_hits=hits, best_rate=hits / len(rows), mean_wrong_step_cost=math.fsum(costs) / len(rows),
                stages=screen["stages"])


def _load_head(checkpoint: Path, device: str):
    from kev.checkpoint import read_meta
    from kev.model import PointerHead

    meta = read_meta(str(checkpoint))
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(device)
    head.load_state_dict(meta.head)
    return head.eval(), meta


def _panel_rows(rows: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]],
                candidate: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for index, (row, left, right) in enumerate(zip(rows, baseline, candidate, strict=True)):
        records.append(dict(index=index, episode_id=row.get("episode_id"), episode_seed=row.get("episode_seed"),
                            ply=row.get("ply"), board=row.get("board"), action=row.get("action"),
                            stage=row["stage"], max_tile=row.get("max_tile"),
                            valid_moves=list(row["valid_moves"]), best_actions=list(row["best_actions"]),
                            baseline=left, pure_teacher=right))
    return records


class _NoEvents:
    """Small event sink for direct library callers and CPU tests."""

    def emit(self, *args: Any, **kwargs: Any) -> None:
        return None


def _validate_staged_rows(rows: Sequence[Mapping[str, Any]], expected: int, name: str,
                          counts: Mapping[str, int] | None = None) -> None:
    if len(rows) != expected:
        raise Round10Error(f"{name} must contain exactly {expected} rows")
    if any(row.get("stage") not in {"early", "middle", "late"} for row in rows):
        raise Round10Error(f"{name} contains an unknown stage")
    if counts is not None:
        actual = {stage: sum(row.get("stage") == stage for row in rows)
                  for stage in counts}
        if actual != dict(counts):
            raise Round10Error(f"{name} stage counts differ: {actual} != {dict(counts)}")


def _baseline_history(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    baseline = Path(resolved["baseline_run"]).resolve()
    folder = baseline / "training"
    result_path = folder / "result.json"
    history_path = folder / "history.json"
    if not result_path.is_file() or not history_path.is_file():
        raise Round10Error("round9 baseline is missing its completed training evidence")
    report = json.loads(result_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if (report.get("status") != "completed" or not isinstance(history, list)
            or not history or history[0].get("epoch") != 0):
        raise Round10Error("round9 baseline training evidence is incomplete")
    expected_identity = resolved.get("baseline_identity")
    if expected_identity and report.get("identity") != expected_identity:
        raise Round10Error("round9 baseline identity differs from resolved inputs")
    return report, history


def _checkpoint_files(checkpoint: Path) -> dict[str, str]:
    names = ("head.pt", *FILES)
    missing = [name for name in names if not (checkpoint / name).is_file()]
    if missing:
        raise Round10Error(f"published checkpoint is missing files: {missing}")
    return {name: digest(checkpoint / name) for name in names}


def _assert_frozen_files(config: Mapping[str, Any], resolved: Mapping[str, Any],
                         checkpoint: Path) -> None:
    frozen = resolved.get("frozen_files", {})
    for name in FILES:
        expected = frozen.get("checkpoint/" + name)
        if expected is not None and digest(checkpoint / name) != expected:
            raise Round10Error(f"frozen checkpoint asset changed: {name}")
    for prefix, root in (("base/", Path(config["base"])),):
        for relative, expected in frozen.items():
            if relative.startswith(prefix) and digest(root / relative[len(prefix):]) != expected:
                raise Round10Error(f"frozen model asset changed: {relative}")


def train(out: str | Path, resolved: Mapping[str, Any], events: Any = None,
          deadline: float | None = None) -> dict[str, Any]:
    """Train the pure-teacher 4k arm and publish round9-compatible evidence.

    The caller owns native configuration and the outer run lock.  This function
    only consumes the locked rows/configuration, stores resumable feature
    shards, and updates the pointer head through :mod:`head_fit`.
    """
    out = Path(out).resolve()
    events = events or _NoEvents()
    config = dict(resolved["config"])
    folder = out / "training"
    folder.mkdir(parents=True, exist_ok=True)
    run_id = str(resolved["identity"])
    if previous := experiment.completed_trial(folder, run_id):
        manifest = Path(previous.get("feature_manifest", ""))
        if (not manifest.is_file()
                or digest(manifest) != previous.get("feature_manifest_sha256")):
            raise Round10Error("completed round10 feature manifest was modified")
        for name, expected in previous.get("data_files", {}).items():
            path = (out / "data" / name) if name != "dev.jsonl" else (Path(config["data"]) / name)
            if not path.is_file() or digest(path) != expected:
                raise Round10Error(f"completed round10 input was modified: {name}")
        return previous

    train_path = out / "data" / "train.jsonl"
    panel_path = out / "data" / "panel.jsonl"
    if not train_path.is_file() or not panel_path.is_file():
        raise Round10Error("round10 train/panel data files are missing")
    expected_files = resolved.get("data_files", {})
    if (expected_files.get("train.jsonl") is not None
            and digest(train_path) != expected_files["train.jsonl"]):
        raise Round10Error("round10 teacher training file changed")
    if (expected_files.get("panel.jsonl") is not None
            and digest(panel_path) != expected_files["panel.jsonl"]):
        raise Round10Error("round10 teacher panel file changed")
    train_rows = read(train_path)
    panel_rows = read(panel_path)
    _validate_staged_rows(train_rows, TRAIN_ROWS, "train",
                          {"early": 1200, "middle": 1200, "late": 1600})
    _validate_staged_rows(panel_rows, PANEL_ROWS, "panel",
                          {"early": 300, "middle": 300, "late": 400})

    dev_path = Path(config["data"]) / "dev.jsonl"
    if resolved.get("dev_file_sha256") and digest(dev_path) != resolved["dev_file_sha256"]:
        raise Round10Error("fixed round10 development file changed")
    dev_rows = read(dev_path)
    _validate_staged_rows(dev_rows, DEV_ROWS, "dev")
    baseline_report, baseline_history = _baseline_history(resolved)

    recipe = head_fit.FitConfig(**dict(resolved["training_recipe"]))
    recipe.validate()
    if recipe.kl_weight != 0.0 or recipe.seed != SEED:
        raise Round10Error("round10 requires the locked pure-teacher KL-zero recipe")
    if baseline_report.get("hyperparameters") != asdict(recipe):
        raise Round10Error("round10 recipe differs from the sealed round9 control")
    effective_deadline = float("inf") if deadline is None else deadline
    started = time.monotonic()
    events.emit("round10_head_fit", trial="teacher-4000-kl0", seed=recipe.seed,
                kl_weight=recipe.kl_weight, train_rows=len(train_rows))

    train_features, dev_features, _panel_features, feature_manifest = _load_training_features(
        out, resolved, config, train_rows, dev_rows, panel_rows, events, effective_deadline)

    from kev.checkpoint import read_meta
    from kev.model import PointerHead

    meta = read_meta(config["checkpoint"])
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(config["device"])
    head.load_state_dict(meta.head)
    if _state_hash(head.state_dict()) != resolved["initial_head_sha256"]:
        raise Round10Error("round10 must start from the pinned official head")
    _validate_rows_features(train_rows, train_features, "train", next(head.parameters()).device)
    _validate_rows_features(dev_rows, dev_features, "dev", next(head.parameters()).device)

    state = experiment.load_fit_state(folder, run_id)
    if state is not None and state.get("config") != asdict(recipe):
        raise Round10Error("saved round10 fit state uses a different recipe")
    dev_refs = head_fit._frozen_reference(head, dev_features)

    def save_epoch(new_state: dict[str, Any]) -> None:
        experiment.save_fit_state(folder, new_state, run_id)
        history = new_state["history"]
        write(folder / "history.json", history)
        entry = history[-1]
        events.emit("round10_head_fit_epoch", trial="teacher-4000-kl0",
                    epoch=entry["epoch"], best_epoch=new_state["best_epoch"],
                    dev_teacher_loss=entry["dev"]["teacher_loss"])

    try:
        state = head_fit.fit(head, train_rows, train_features, dev_rows, dev_features,
                             config=recipe, state=state, on_epoch=save_epoch,
                             deadline=effective_deadline)
    except head_fit.BudgetStop as error:
        # head_fit rolls back the unfinished epoch before constructing this
        # state.  Persist that exact complete-epoch state for a safe resume.
        experiment.save_fit_state(folder, error.state, run_id)
        write(folder / "history.json", error.state["history"])
        raise Round10BudgetStop(error.state) from error

    experiment.save_fit_state(folder, state, run_id)
    history = state["history"]
    write(folder / "history.json", history)
    experiment.history_csv(folder / "learning-curves.csv", history)
    if not history or history[0].get("epoch") != 0:
        raise Round10Error("head fit did not record an epoch-zero baseline")
    _check_initial_metrics(history[0], baseline_history[0])
    epoch0_metrics = _initial_metric_view(history[0]["dev"])
    baseline_epoch0_metrics = _initial_metric_view(baseline_history[0]["dev"])
    if (state.get("config") != asdict(recipe)
            or state.get("best_epoch") != min(history, key=lambda item: item["dev"]["teacher_loss"])["epoch"]
            or any(item[part]["total_loss"] != item[part]["teacher_loss"]
                   for item in history for part in ("train", "dev"))):
        raise Round10Error("round10 KL-zero history or best-epoch selection is inconsistent")

    best_epoch = int(state["best_epoch"])
    best_head = copy.deepcopy(head)
    head_fit.load_best_head(best_head, state).requires_grad_(False).eval()
    metrics, predictions = head_fit.evaluate_head(best_head, dev_rows, dev_features,
                                                  references=dev_refs, kl_weight=0.0)
    if abs(metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
        raise Round10Error("restored best head disagrees with the selected development loss")
    checkpoint = experiment.save_best_checkpoint(
        folder, {**config, "mode": "frozen_encoder_head_only"}, meta,
        state["best_head_state"], run_id, best_epoch)
    loaded_meta = read_meta(str(checkpoint))
    provenance = loaded_meta.extra.get("kev2048_experiment", {})
    expected_head = state["best_head_state"]
    if (provenance.get("identity") != run_id or provenance.get("best_epoch") != best_epoch
            or loaded_meta.temperature != 1.0 or set(loaded_meta.head) != set(expected_head)
            or any(not torch.equal(loaded_meta.head[name].cpu(), value.cpu())
                   for name, value in expected_head.items())):
        raise Round10Error("published round10 checkpoint provenance differs from the selected head")
    _assert_frozen_files(config, resolved, checkpoint)

    from . import native

    tokenizer, reloaded, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
    loaded_predictions = improve_fit.predict(reloaded.head, dev_rows, dev_features)
    reload_cached = experiment.assert_prediction_parity(predictions, loaded_predictions)
    native_indices = experiment.stratified_indices(dev_rows, maximum=FIXED_NATIVE_ROWS)
    native_report = native.parity(tokenizer, reloaded,
                                  [dev_rows[index] for index in native_indices],
                                  [dev_features[index] for index in native_indices])
    del tokenizer, reloaded
    predictions_path = folder / "dev-predictions.json"
    write(predictions_path, loaded_predictions)
    pointer = improve.read_json(folder / "state.json")
    if not pointer or not pointer.get("file"):
        raise Round10Error("head fit state pointer was not published")
    artifacts = {name: digest(folder / name)
                 for name in ("history.json", "learning-curves.csv", "dev-predictions.json", "state.json",
                              pointer["file"])}
    checkpoint_files = _checkpoint_files(checkpoint)
    completed_epochs = int(history[-1]["epoch"])
    report = dict(
        status="completed", identity=run_id, arm="teacher-4000-kl0",
        train_rows=len(train_rows), dev_rows=len(dev_rows), training_seed=recipe.seed,
        hyperparameters=asdict(recipe), initial_head_sha256=resolved["initial_head_sha256"],
        initial_teacher_metrics_equal=True, best_epoch=best_epoch,
        epoch0_dev_teacher_metrics=epoch0_metrics,
        baseline_epoch0_dev_teacher_metrics=baseline_epoch0_metrics,
        completed_epochs=completed_epochs, stop_reason=state.get("stopped") or "reached_max_epochs",
        total_update_steps=completed_epochs * math.ceil(len(train_rows) / recipe.batch_size),
        best_dev_teacher_loss=float(state["best_dev_teacher_loss"]), checkpoint_files=checkpoint_files,
        artifacts=artifacts, reload_cached_dev=reload_cached, reload_official_native=native_report,
        screen=improve_fit.screen_metrics(dev_rows, loaded_predictions),
        feature_manifest=str((out / "features" / "manifest.json").resolve()),
        feature_manifest_sha256=digest(out / "features" / "manifest.json"),
        data_files={"train.jsonl": digest(train_path), "panel.jsonl": digest(panel_path),
                    "dev.jsonl": digest(dev_path)},
        baseline_run=str(Path(resolved["baseline_run"]).resolve()),
        source_run=str(Path(resolved["source_run"]).resolve()),
        elapsed_seconds=time.monotonic() - started,
    )
    improve.lock_json(folder / "result.json", report)
    events.emit("round10_head_fit_completed", trial="teacher-4000-kl0", best_epoch=best_epoch,
                dev_teacher_loss=report["best_dev_teacher_loss"], R=report["screen"]["R"])
    return report


def evaluate_panel(out: str | Path, resolved: Mapping[str, Any], events: Any = None,
                   deadline: float | None = None) -> dict[str, Any]:
    """Score the fixed 1k panel with the sealed baseline and pure-teacher heads."""
    out = Path(out).resolve()
    events = events or _NoEvents()
    config = dict(resolved["config"])
    panel_dir = out / "panel"
    result_path = panel_dir / "result.json"
    if result_path.is_file():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("status") != "completed" or existing.get("identity") != resolved["identity"]:
            raise Round10Error("round10 panel evidence has an invalid completion identity")
        predictions = Path(existing.get("predictions", ""))
        if not predictions.is_absolute():
            predictions = (out / predictions).resolve()
        if (not predictions.is_file()
                or digest(predictions) != existing.get("predictions_sha256")
                or existing.get("artifacts", {}).get("predictions.json") != digest(predictions)):
            raise Round10Error("completed round10 panel evidence was modified")
        manifest = Path(existing.get("feature_manifest", ""))
        if not manifest.is_absolute():
            manifest = (out / manifest).resolve()
        if (not manifest.is_file()
                or digest(manifest) != existing.get("feature_manifest_sha256")):
            raise Round10Error("completed round10 panel feature manifest was modified")
        panel_data = out / "data" / "panel.jsonl"
        if (existing.get("panel_data_sha256") is not None
                and (not panel_data.is_file()
                     or digest(panel_data) != existing["panel_data_sha256"])):
            raise Round10Error("completed round10 panel input was modified")
        return existing
    panel_path = out / "data" / "panel.jsonl"
    if not panel_path.is_file():
        raise Round10Error("round10 panel data file is missing")
    panel_rows = read(panel_path)
    _validate_staged_rows(panel_rows, PANEL_ROWS, "panel",
                          {"early": 300, "middle": 300, "late": 400})
    manifest_path = out / "features" / "manifest.json"
    if not manifest_path.is_file():
        raise Round10Error("round10 feature manifest is missing; train first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("identity") != resolved["identity"]:
        raise Round10Error("round10 feature manifest identity differs from resolved inputs")
    if (manifest.get("data_files", {}).get("panel.jsonl") is not None
            and manifest["data_files"]["panel.jsonl"] != digest(panel_path)):
        raise Round10Error("round10 panel input differs from its feature manifest")
    panel_features = _read_cached_split(out, "panel", panel_rows, manifest, config["device"])
    baseline_checkpoint = Path(resolved["baseline_run"]) / "training" / "checkpoint"
    candidate_checkpoint = out / "training" / "checkpoint"
    if not baseline_checkpoint.is_dir() or not candidate_checkpoint.is_dir():
        raise Round10Error("both baseline and pure-teacher checkpoints are required")
    baseline_head, _ = _load_head(baseline_checkpoint, config["device"])
    candidate_head, _ = _load_head(candidate_checkpoint, config["device"])
    baseline_predictions = improve_fit.predict(baseline_head, panel_rows, panel_features)
    candidate_predictions = improve_fit.predict(candidate_head, panel_rows, panel_features)
    baseline_metrics = _panel_summary(panel_rows, baseline_predictions)
    candidate_metrics = _panel_summary(panel_rows, candidate_predictions)
    records = _panel_rows(panel_rows, baseline_predictions, candidate_predictions)
    panel_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = panel_dir / "predictions.json"
    write(predictions_path, records)
    report = dict(
        status="completed", identity=resolved["identity"], rows=len(panel_rows),
        stage_counts={stage: sum(row["stage"] == stage for row in panel_rows)
                      for stage in ("early", "middle", "late")},
        feature_manifest=str(manifest_path.resolve()), feature_manifest_sha256=digest(manifest_path),
        panel_data_sha256=digest(panel_path),
        baseline_checkpoint=str(baseline_checkpoint.resolve()),
        pure_teacher_checkpoint=str(candidate_checkpoint.resolve()),
        baseline=baseline_metrics, pure_teacher=candidate_metrics,
        predictions=str(predictions_path.resolve()), predictions_sha256=digest(predictions_path),
        artifacts={"predictions.json": digest(predictions_path)}, final_test_seeds_used=0,
    )
    improve.lock_json(panel_dir / "result.json", report)
    events.emit("round10_panel_completed", rows=len(panel_rows),
                baseline_R=baseline_metrics["R"], pure_teacher_R=candidate_metrics["R"])
    return report


__all__ = ["Round10BudgetStop", "Round10Error", "evaluate_panel", "train"]

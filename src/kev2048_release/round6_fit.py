"""Strict matched-view 2k sequential head experiment.

This module is intentionally separate from the production training entry point.
It alternates each board's original feature presentation with a genuinely
re-encoded reverse presentation for exactly 22 completed epochs.  The frozen
official head supplies the KL reference independently for each presentation.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import random
import time
from typing import Any, Mapping, Sequence

import torch

from . import head_fit
from . import improve_fit
from .experiment import ExperimentBudgetStop


EPOCHS = 22
SELECTED_EPOCHS = (6, 10, 14, 18, 22)
LR = 8e-5
KL_WEIGHT = .15
WEIGHT_DECAY = .02
GRAD_CLIP = 1.0
BATCH_SIZE = 64
SEED = 96729100


class Round6Error(ValueError):
    """Invalid matched-view input or an inconsistent persisted round."""


class Round6BudgetStop(ExperimentBudgetStop):
    """The deadline arrived before the current epoch completed."""

    def __init__(self, state: dict[str, Any]):
        super().__init__("round6 budget expired at an epoch boundary")
        self.state = state


def _json_hash(value: Any) -> str:
    try:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise Round6Error("run identity/groups must be JSON serializable") from error
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_torch(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _row_identity(row: Mapping[str, Any]) -> Any:
    if "episode_id" in row and "ply" in row:
        return [row["episode_id"], row["ply"]]
    if "board" in row:
        return row["board"]
    raise Round6Error("matched rows need episode_id/ply or board identity")


def _validate_view(rows: Sequence[Mapping[str, Any]], features: Sequence[tuple[torch.Tensor, torch.Tensor]], name: str) -> None:
    try:
        head_fit._validate_inputs(rows, features, name)
    except head_fit.FitError as error:
        raise Round6Error(str(error)) from error
    stages = {row.get("stage") for row in rows}
    if stages != set(improve_fit.STAGES):
        raise Round6Error(f"{name} must contain early, middle, and late stages for screen R")
    if any(row.get("action_values") is None for row in rows):
        raise Round6Error(f"{name} requires action_values for screen R")


def _validate_matched(train: Sequence[Mapping[str, Any]], reverse_rows: Sequence[Mapping[str, Any]],
                      normal_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
                      reverse_features: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
    if not train or len(train) != len(reverse_rows) or len(train) != len(normal_features) or len(train) != len(reverse_features):
        raise Round6Error("normal/reverse train rows and features must have equal non-zero length")
    _validate_view(train, normal_features, "normal_train")
    _validate_view(reverse_rows, reverse_features, "reverse_train")
    for index, (left, right) in enumerate(zip(train, reverse_rows, strict=True)):
        if _row_identity(left) != _row_identity(right):
            raise Round6Error(f"reverse row identity mismatch at index {index}")
        if set(left["valid_moves"]) != set(right["valid_moves"]):
            raise Round6Error(f"reverse valid_moves set mismatch at index {index}")
        if set(left["best_actions"]) != set(right["best_actions"]):
            raise Round6Error(f"reverse best_actions set mismatch at index {index}")
        if left["action_values"] != right["action_values"]:
            raise Round6Error(f"reverse action_values mismatch at index {index}")


def _validate_head(head: torch.nn.Module) -> None:
    try:
        parameters = list(head.parameters())
    except AttributeError as error:
        raise Round6Error("head must be a torch module") from error
    if not parameters or any(parameter.dtype != torch.float32 or not parameter.requires_grad for parameter in parameters):
        raise Round6Error("round6 requires an FP32 head")
    if any(parameter.device.type == "meta" for parameter in parameters):
        raise Round6Error("round6 head cannot be on meta device")
    if getattr(head, "temperature", 1.0) != 1.0:
        raise Round6Error("round6 requires a head with temperature 1")


def _validate_groups(groups: Sequence[Any], count: int) -> None:
    if not isinstance(groups, Sequence) or len(groups) != count:
        raise Round6Error("groups must contain one binary view group per training row")
    values = list(groups)
    if any(type(value) is not int or value not in (0, 1) for value in values):
        raise Round6Error("groups must contain only integer 0/1 view groups")
    if count % 2 or values.count(0) != values.count(1):
        raise Round6Error("round6 requires balanced normal/reverse groups")


def _validate_feature_contract(features: Sequence[tuple[torch.Tensor, torch.Tensor]],
                               device: torch.device, name: str) -> None:
    width = None
    for index, (query, options) in enumerate(features):
        if query.dtype != torch.float32 or options.dtype != torch.float32:
            raise Round6Error(f"{name}[{index}] features must be FP32")
        if query.device != device or options.device != device:
            raise Round6Error(f"{name}[{index}] features must be on the head device")
        if width is None:
            width = query.shape[0]
        elif query.shape[0] != width:
            raise Round6Error(f"{name} query widths must match")


def _view_metrics(head, rows, features, references):
    """Return optimization metrics plus the official weighted screen metrics."""
    metrics = head_fit._metrics(head, rows, features, references, KL_WEIGHT)
    try:
        predictions = improve_fit.predict(head, rows, features)
        screen = improve_fit.screen_metrics(rows, predictions)
    except (head_fit.FitError, ValueError) as error:
        raise Round6Error(f"round6 screen metrics failed: {error}") from error
    metrics["R"] = float(screen["R"])
    metrics["screen"] = screen
    # Keep the raw action-value regret from the optimization metrics separate
    # from the normalized 50/35/15 screening cost named R.
    return metrics


def _state_payload(head, optimizer, epoch: int, history: list[dict[str, Any]], run_identity: Any,
                   reference_normal: Mapping[str, torch.Tensor], reference_reverse: Mapping[str, torch.Tensor],
                   groups_sha256: str, stopped: str | None = None) -> dict[str, Any]:
    def cpu_value(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cpu_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cpu_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cpu_value(item) for item in value)
        return deepcopy(value)

    return dict(schema_version=1, identity=run_identity, completed_epoch=epoch,
                next_epoch=epoch + 1, head_state={key: value.detach().cpu().clone() for key, value in head.state_dict().items()},
                optimizer_state=cpu_value(optimizer.state_dict()), history=deepcopy(history),
                reference_normal={key: value.detach().cpu().clone() for key, value in reference_normal.items()},
                reference_reverse={key: value.detach().cpu().clone() for key, value in reference_reverse.items()},
                groups_sha256=groups_sha256, config=dict(epochs=EPOCHS, lr=LR, kl_weight=KL_WEIGHT,
                    weight_decay=WEIGHT_DECAY, grad_clip=GRAD_CLIP, batch_size=BATCH_SIZE, seed=SEED),
                stopped=stopped)


def _load_latest(folder: Path, run_identity: Any) -> dict[str, Any] | None:
    path = folder / "latest.pt"
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("identity") != run_identity or payload.get("schema_version") != 1:
        raise Round6Error("latest round6 state identity/schema mismatch")
    return payload


def load_epoch(folder: str | Path, run_identity: Any, epoch: int) -> dict[str, torch.Tensor]:
    """Load one of the five retained complete epoch head states."""
    if epoch not in SELECTED_EPOCHS:
        raise Round6Error(f"retained round6 epochs are {SELECTED_EPOCHS}")
    path = Path(folder) / "epochs" / f"epoch-{epoch:02d}.pt"
    if not path.exists():
        raise Round6Error(f"round6 epoch {epoch} is not available")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("identity") != run_identity or payload.get("completed_epoch") != epoch:
        raise Round6Error("round6 epoch state identity/epoch mismatch")
    return {key: value.detach().cpu().clone() for key, value in payload["head_state"].items()}


def _persist(folder: Path, payload: dict[str, Any], epoch: int) -> None:
    if epoch in SELECTED_EPOCHS:
        # Publish retained epoch evidence before moving the resumable pointer.
        _atomic_torch(folder / "epochs" / f"epoch-{epoch:02d}.pt", payload)
    _atomic_torch(folder / "latest.pt", payload)
    _atomic_json(folder / "history.json", payload.get("history", []))


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError


def fit(head: torch.nn.Module, train: Sequence[Mapping[str, Any]], reverse_rows: Sequence[Mapping[str, Any]],
        normal_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
        reverse_features: Sequence[tuple[torch.Tensor, torch.Tensor]], groups: Any,
        dev: Sequence[Mapping[str, Any]], dev_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
        folder: str | Path, run_identity: Any, events: Any = None,
        deadline: float | None = None) -> dict[str, Any]:
    """Run or resume the fixed 22-epoch alternating-view experiment."""
    _validate_head(head)
    _validate_matched(train, reverse_rows, normal_features, reverse_features)
    _validate_groups(groups, len(train))
    _validate_view(dev, dev_features, "dev")
    device = next(head.parameters()).device
    _validate_feature_contract(normal_features, device, "normal_train")
    _validate_feature_contract(reverse_features, device, "reverse_train")
    _validate_feature_contract(dev_features, device, "dev")
    widths = {pair[0].shape[0] for pair in (*normal_features, *reverse_features, *dev_features)}
    if len(widths) != 1:
        raise Round6Error("normal, reverse, and dev feature widths must match")
    group_values = list(groups)
    groups_sha256 = _json_hash(groups)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "input-lock.json"
    descriptor = dict(schema_version=1, identity=run_identity, groups_sha256=groups_sha256,
                      train_rows=len(train), dev_rows=len(dev), epochs=EPOCHS)
    if lock.exists():
        old = json.loads(lock.read_text(encoding="utf-8"))
        if old != descriptor:
            raise Round6Error("round6 input identity or shape changed on resume")
    else:
        _atomic_json(lock, descriptor)
    state = _load_latest(folder, run_identity)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    initial_normal = {key: value.detach().clone() for key, value in head.state_dict().items()}
    initial_reverse = {key: value.detach().clone() for key, value in head.state_dict().items()}
    if state is not None:
        if state.get("groups_sha256") != groups_sha256:
            raise Round6Error("round6 groups changed on resume")
        head.load_state_dict(state["head_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        initial_normal = {key: value.to(next(head.parameters()).device) for key, value in state["reference_normal"].items()}
        initial_reverse = {key: value.to(next(head.parameters()).device) for key, value in state["reference_reverse"].items()}
        history = list(state["history"])
        start_epoch = int(state["next_epoch"])
        if state.get("stopped"):
            return _summary(folder, state, run_identity)
    else:
        history = []
        start_epoch = 1
    if start_epoch > EPOCHS:
        return _summary(folder, state, run_identity)
    reference_normal_model = deepcopy(head)
    reference_normal_model.load_state_dict(initial_normal)
    reference_reverse_model = deepcopy(head)
    reference_reverse_model.load_state_dict(initial_reverse)
    try:
        _check_deadline(deadline)
        normal_refs = head_fit._frozen_reference(reference_normal_model, normal_features)
        _check_deadline(deadline)
        reverse_refs = head_fit._frozen_reference(reference_reverse_model, reverse_features)
        _check_deadline(deadline)
        dev_refs = head_fit._frozen_reference(reference_normal_model, dev_features)
        _check_deadline(deadline)
    except TimeoutError:
        previous = _state_payload(head, optimizer, start_epoch - 1, history, run_identity,
                                  initial_normal, initial_reverse, groups_sha256)
        _persist(folder, previous, start_epoch - 1)
        raise Round6BudgetStop(previous)
    del reference_normal_model, reference_reverse_model
    for epoch in range(start_epoch, EPOCHS + 1):
        snapshot_head = {key: value.detach().clone() for key, value in head.state_dict().items()}
        snapshot_optimizer = deepcopy(optimizer.state_dict())
        try:
            _check_deadline(deadline)
            order = list(range(len(train)))
            random.Random(SEED + epoch).shuffle(order)
            # Group 0 starts in the native presentation and group 1 starts in
            # the re-encoded presentation; every row flips on every epoch.
            reverse_by_index = [((group_values[index] + epoch - 1) % 2) == 1
                                for index in range(len(train))]
            head.train()
            for begin in range(0, len(order), BATCH_SIZE):
                _check_deadline(deadline)
                indices = order[begin:begin + BATCH_SIZE]
                batch_rows = [reverse_rows[index] if reverse_by_index[index] else train[index]
                              for index in indices]
                batch_features = [reverse_features[index] if reverse_by_index[index] else normal_features[index]
                                  for index in indices]
                batch_refs = [reverse_refs[index] if reverse_by_index[index] else normal_refs[index]
                              for index in indices]
                optimizer.zero_grad(set_to_none=True)
                logits = head_fit._predict_batch(head, batch_features)
                losses = [head_fit._row_loss(logit, row, reference, KL_WEIGHT)[1]
                          for logit, row, reference in zip(logits, batch_rows, batch_refs, strict=True)]
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise Round6Error("round6 produced non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
            _check_deadline(deadline)
            metric_rows = [reverse_rows[index] if reverse_by_index[index] else train[index]
                           for index in range(len(train))]
            metric_features = [reverse_features[index] if reverse_by_index[index] else normal_features[index]
                               for index in range(len(train))]
            metric_refs = [reverse_refs[index] if reverse_by_index[index] else normal_refs[index]
                           for index in range(len(train))]
            train_metrics = _view_metrics(head, metric_rows, metric_features, metric_refs)
            _check_deadline(deadline)
            dev_metrics = _view_metrics(head, dev, dev_features, dev_refs)
        except TimeoutError:
            head.load_state_dict(snapshot_head)
            optimizer.load_state_dict(snapshot_optimizer)
            previous = _state_payload(head, optimizer, epoch - 1, history, run_identity,
                                      initial_normal, initial_reverse, groups_sha256)
            _persist(folder, previous, epoch - 1)
            raise Round6BudgetStop(previous)
        reverse_rows_count = sum(reverse_by_index)
        entry = dict(epoch=epoch, view="mixed", normal_rows=len(train) - reverse_rows_count,
                     reverse_rows=reverse_rows_count,
                     view_counts=dict(normal=len(train) - reverse_rows_count, reverse=reverse_rows_count),
                     # 0/1 is the actual per-board presentation for audit and
                     # resume checks; the aggregate counts are retained for
                     # cheap event consumers.
                     view_assignment=[int(value) for value in reverse_by_index],
                     train=train_metrics,
                     dev=dev_metrics, train_rows=len(train), dev_rows=len(dev))
        history.append(entry)
        payload = _state_payload(head, optimizer, epoch, history, run_identity,
                                 initial_normal, initial_reverse, groups_sha256,
                                 "completed" if epoch == EPOCHS else None)
        _persist(folder, payload, epoch)
        if events is not None and hasattr(events, "emit"):
            events.emit("round6_epoch", epoch=epoch, view=entry["view"],
                        normal_rows=entry["normal_rows"], reverse_rows=entry["reverse_rows"],
                        train_loss=train_metrics["teacher_loss"], train_best_rate=train_metrics["best_rate"],
                        dev_loss=dev_metrics["teacher_loss"], dev_R=dev_metrics["R"])
    return _summary(folder, payload, run_identity)


def _summary(folder: Path, payload: dict[str, Any], run_identity: Any) -> dict[str, Any]:
    history_path = folder / "history.json"
    expected_history = payload.get("history", [])
    try:
        current_history = json.loads(history_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        current_history = None
    if current_history != expected_history:
        _atomic_json(history_path, expected_history)
    descriptor_path = folder / "input-lock.json"
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8")) if descriptor_path.exists() else {}
    return dict(status="completed" if payload.get("completed_epoch") == EPOCHS else "in_progress",
                identity=run_identity, completed_epoch=int(payload.get("completed_epoch", 0)),
                next_epoch=int(payload.get("next_epoch", 1)), history_path=str(history_path),
                retained_epochs=[epoch for epoch in SELECTED_EPOCHS
                                 if (folder / "epochs" / f"epoch-{epoch:02d}.pt").exists()],
                latest_state_path=str(folder / "latest.pt"),
                dev_rows=payload.get("dev_rows", descriptor.get("dev_rows")),
                train_rows=payload.get("train_rows", descriptor.get("train_rows")), epochs=EPOCHS)


"""Deterministic, resumable optimization of a frozen Kev pointer head.

The module intentionally knows nothing about the Kev model loader or the
encoder.  It consumes the ``(query, options)`` feature tuples produced by the
encoder and can therefore be used with either a live model or feature-cache
files.  Only the supplied head parameters are updated.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import random
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from torch.nn import functional as F


class FitError(ValueError):
    """Invalid training rows, features, or fit configuration."""


class BudgetStop(RuntimeError):
    """Raised when a fit cannot finish the current epoch before its deadline."""

    def __init__(self, state: dict[str, Any], message: str = "fit budget expired at an epoch boundary"):
        super().__init__(message)
        self.state = state


@dataclass(frozen=True)
class FitConfig:
    lr: float = 8e-5
    kl_weight: float = .15
    weight_decay: float = .02
    grad_clip: float = 1.0
    batch_size: int = 64
    max_epochs: int = 30
    seed: int = 96729100
    improvement_threshold: float = .005
    patience: int = 3

    def validate(self) -> None:
        if not (math.isfinite(self.lr) and self.lr > 0):
            raise FitError("lr must be finite and positive")
        if not (math.isfinite(self.kl_weight) and self.kl_weight >= 0):
            raise FitError("kl_weight must be finite and non-negative")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise FitError("weight_decay must be finite and non-negative")
        if not (math.isfinite(self.grad_clip) and self.grad_clip > 0):
            raise FitError("grad_clip must be finite and positive")
        if self.batch_size < 1 or self.max_epochs < 0 or self.patience < 1:
            raise FitError("batch_size, max_epochs and patience must be positive")
        if not (math.isfinite(self.improvement_threshold) and 0 <= self.improvement_threshold < 1):
            raise FitError("improvement_threshold must be in [0, 1)")


def _finite_tensor(x: Any, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor) or x.numel() == 0 or not x.is_floating_point() or not torch.isfinite(x).all():
        raise FitError(f"{name} must be a non-empty finite floating tensor")
    return x


def _validate_inputs(rows: Sequence[Mapping[str, Any]], features: Sequence[tuple[torch.Tensor, torch.Tensor]], name: str) -> None:
    if not rows or len(rows) != len(features):
        raise FitError(f"{name} rows/features must be non-empty and have equal length")
    for index, (row, pair) in enumerate(zip(rows, features, strict=True)):
        if not isinstance(row, Mapping) or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise FitError(f"{name}[{index}] has invalid row or feature tuple")
        q = _finite_tensor(pair[0], f"{name}[{index}].query")
        k = _finite_tensor(pair[1], f"{name}[{index}].options")
        if q.ndim != 1 or k.ndim != 2 or k.shape[1] != q.shape[0]:
            raise FitError(f"{name}[{index}] feature shapes must be [d] and [K,d]")
        moves = row.get("valid_moves")
        best = row.get("best_actions")
        if not isinstance(moves, Sequence) or len(moves) < 2 or len(moves) != k.shape[0] or len(set(moves)) != len(moves):
            raise FitError(f"{name}[{index}] valid_moves must match at least two unique options")
        if not isinstance(best, Sequence) or not best or not set(best).issubset(set(moves)):
            raise FitError(f"{name}[{index}] best_actions must be a non-empty legal subset")
        values = row.get("action_values")
        if values is not None:
            if set(values) != set(moves) or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()):
                raise FitError(f"{name}[{index}] action_values must cover finite legal options")


def _device(head: torch.nn.Module) -> torch.device:
    try:
        return next(head.parameters()).device
    except StopIteration as error:
        raise FitError("head must have parameters") from error


def _predict_one(head: torch.nn.Module, pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    logits = head(pair[0], pair[1])
    if logits.ndim != 1 or logits.shape[0] != pair[1].shape[0] or not torch.isfinite(logits).all():
        raise FitError("head returned invalid logits")
    return logits


def _predict_batch(head: torch.nn.Module, pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
    """Use PointerHead's linear projections in one pass when available.

    The fallback calls the public ``forward`` method and supports the tiny
    compatible heads used by tests and future checkpoints.
    """
    if not pairs:
        return []
    many = getattr(head, "many", None)
    if callable(many):
        queries = torch.stack([pair[0] for pair in pairs], dim=0)
        options = torch.cat([pair[1] for pair in pairs], dim=0)
        owners = torch.repeat_interleave(torch.arange(len(pairs), device=queries.device),
                                         torch.tensor([pair[1].shape[0] for pair in pairs], device=queries.device))
        flat = many(queries, options, owners)
        expected = sum(pair[1].shape[0] for pair in pairs)
        if flat.ndim != 1 or flat.shape[0] != expected or not torch.isfinite(flat).all():
            raise FitError("head.many returned invalid logits")
        return list(flat.split([pair[1].shape[0] for pair in pairs]))
    q_layer, k_layer, scale = getattr(head, "q", None), getattr(head, "k", None), getattr(head, "scale", None)
    if q_layer is None or k_layer is None or scale is None:
        return [_predict_one(head, pair) for pair in pairs]
    groups: dict[int, list[int]] = {}
    for i, (_, options) in enumerate(pairs):
        groups.setdefault(int(options.shape[0]), []).append(i)
    outputs: list[torch.Tensor | None] = [None] * len(pairs)
    for count, indices in groups.items():
        qs = torch.stack([pairs[i][0] for i in indices], dim=0)
        ks = torch.stack([pairs[i][1] for i in indices], dim=0)
        qv = q_layer(qs)
        kv = k_layer(ks)
        logits = (kv * qv[:, None, :]).sum(-1) * scale
        for position, index in enumerate(indices):
            outputs[index] = logits[position]
    return [x if x is not None else _predict_one(head, pairs[i]) for i, x in enumerate(outputs)]


def _frozen_reference(head: torch.nn.Module, features: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
    was_training = head.training
    head.train()  # training mode makes PointerHead temperature exactly 1.0
    with torch.no_grad():
        refs = [_predict_one(head, pair).softmax(-1) for pair in features]
    head.train(was_training)
    return refs


def _row_loss(logits: torch.Tensor, row: Mapping[str, Any], reference: torch.Tensor, kl_weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    logp = logits.log_softmax(-1)
    mask = torch.tensor([move in row["best_actions"] for move in row["valid_moves"]], dtype=torch.bool, device=logits.device)
    # The best-action set may contain every legal option.  Clamp the tiny
    # negative round-off from logsumexp(log_softmax(.)) to the mathematical
    # lower bound of zero, while leaving positive-loss gradients untouched.
    teacher = (-torch.logsumexp(logp[mask], dim=0)).clamp_min(0)
    kl = F.kl_div(logp, reference.to(logits.device), reduction="sum")
    total = teacher + kl_weight * kl
    if not torch.isfinite(total):
        raise FitError("non-finite loss")
    return teacher, total


def _regret(row: Mapping[str, Any], logits: torch.Tensor) -> float:
    values = row.get("action_values")
    if values is None:
        return 0.0
    predicted = row["valid_moves"][int(logits.argmax().item())]
    return float(max(values.values()) - values[predicted])


def _metrics(head: torch.nn.Module, rows: Sequence[Mapping[str, Any]], features: Sequence[tuple[torch.Tensor, torch.Tensor]], refs: Sequence[torch.Tensor], kl_weight: float) -> dict[str, Any]:
    was_training = head.training
    head.train()
    teacher_total = total_total = regret_total = 0.0
    best_hits = 0
    buckets: dict[tuple[str, str, str], list[tuple[float, float, float, bool]]] = {}
    with torch.no_grad():
        # Match official per-board pointer arithmetic for selection metrics.
        # Training mini-batches still use many() and its efficient gradients.
        logits_list = [_predict_one(head, pair) for pair in features]
        for row, logits, reference in zip(rows, logits_list, refs, strict=True):
            teacher, total = _row_loss(logits, row, reference, kl_weight)
            regret = _regret(row, logits)
            hit = row["valid_moves"][int(logits.argmax().item())] in row["best_actions"]
            teacher_total += float(teacher); total_total += float(total); regret_total += regret; best_hits += int(hit)
            key = (str(row.get("stage", "unknown")), str(bool(row.get("crowded", False))), str(row.get("source_policy", "unknown")))
            buckets.setdefault(key, []).append((float(teacher), float(total), regret, hit))
    head.train(was_training)
    n = len(rows)
    result = dict(teacher_loss=teacher_total / n, total_loss=total_total / n,
                  best_hits=best_hits, best_rate=best_hits / n, raw_teacher_regret=regret_total / n, n=n, slices={})
    for key, values in sorted(buckets.items()):
        result["slices"]["/".join(key)] = dict(n=len(values),
            teacher_loss=sum(x[0] for x in values) / len(values), total_loss=sum(x[1] for x in values) / len(values),
            raw_teacher_regret=sum(x[2] for x in values) / len(values), best_hits=sum(x[3] for x in values),
            best_rate=sum(x[3] for x in values) / len(values))
    return result


def _state(head: torch.nn.Module, optimizer: torch.optim.Optimizer, next_epoch: int, history: list[dict[str, Any]],
           best_loss: float, best_head: Mapping[str, torch.Tensor], anchor_loss: float, stale_epochs: int,
           config: FitConfig, stopped: str | None = None,
           reference_head: Mapping[str, torch.Tensor] | None = None,
           best_epoch: int = 0) -> dict[str, Any]:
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

    return dict(schema_version=1, next_epoch=int(next_epoch), history=deepcopy(history),
                head_state={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                optimizer_state=cpu_value(optimizer.state_dict()), best_dev_teacher_loss=float(best_loss),
                best_head_state={k: v.detach().cpu().clone() for k, v in best_head.items()},
                best_epoch=int(best_epoch),
                reference_head_state=None if reference_head is None else {
                    k: v.detach().cpu().clone() for k, v in reference_head.items()},
                significant_anchor_loss=float(anchor_loss), significant_stale_epochs=int(stale_epochs),
                config=asdict(config), seed=config.seed, stopped=stopped)


def fit(head: torch.nn.Module, train_rows: Sequence[Mapping[str, Any]], train_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
        dev_rows: Sequence[Mapping[str, Any]], dev_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
        config: FitConfig | None = None, state: Mapping[str, Any] | None = None,
        on_epoch: Callable[[dict[str, Any]], None] | None = None,
        deadline: float | None = None) -> dict[str, Any]:
    """Fit a head, returning a checkpointable state and the best head.

    ``on_epoch`` is called only after a complete epoch has been evaluated.  If
    ``deadline`` arrives in an epoch, that epoch is rolled back and
    :class:`BudgetStop` carries the last complete state.
    """
    if state is not None:
        try:
            saved_config = FitConfig(**state["config"])
        except (KeyError, TypeError, ValueError) as error:
            raise FitError("invalid fit state config") from error
        if config is None:
            config = saved_config
        elif asdict(config) != asdict(saved_config):
            raise FitError("explicit config does not match resumable fit state")
    else:
        config = config or FitConfig()
    config.validate()
    _validate_inputs(train_rows, train_features, "train")
    _validate_inputs(dev_rows, dev_features, "dev")
    if len({tuple(x[0].shape) for x in train_features + dev_features}) != 1:
        raise FitError("all query feature shapes must match")
    if _device(head).type == "meta":
        raise FitError("head cannot be on meta device")
    initial_reference = {k: v.detach().clone() for k, v in head.state_dict().items()}
    if state is not None and state.get("reference_head_state") is not None:
        initial_reference = {k: v.to(_device(head)) for k, v in state["reference_head_state"].items()}
    head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    reference_model = deepcopy(head)
    reference_model.load_state_dict(initial_reference)
    reference_model.to(_device(head))
    train_refs = _frozen_reference(reference_model, train_features)
    dev_refs = _frozen_reference(reference_model, dev_features)
    del reference_model
    history: list[dict[str, Any]] = []
    best_head = {k: v.detach().clone() for k, v in head.state_dict().items()}
    baseline = _metrics(head, dev_rows, dev_features, dev_refs, config.kl_weight)
    best_loss = float(baseline["teacher_loss"]); anchor_loss = best_loss; stale = 0; best_epoch = 0
    if state is not None:
        try:
            head.load_state_dict(state["head_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            history = deepcopy(state["history"])
            best_loss = float(state["best_dev_teacher_loss"])
            best_head = {k: v.to(_device(head)) for k, v in state["best_head_state"].items()}
            anchor_loss = float(state["significant_anchor_loss"]); stale = int(state["significant_stale_epochs"])
            best_epoch = int(state.get("best_epoch", 0))
            next_epoch = int(state["next_epoch"])
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            raise FitError("invalid fit state") from error
    else:
        baseline_train = _metrics(head, train_rows, train_features, train_refs, config.kl_weight)
        history.append(dict(epoch=0, train=baseline_train, dev=baseline, significant_improvement=True, best=True))
        next_epoch = 1
    if next_epoch > config.max_epochs or (state is not None and state.get("stopped")):
        return _state(head, optimizer, next_epoch, history, best_loss, best_head, anchor_loss, stale, config,
                      state.get("stopped") if state is not None else None, reference_head=initial_reference,
                      best_epoch=best_epoch)
    for epoch in range(next_epoch, config.max_epochs + 1):
        if deadline is not None and time.time() >= deadline:
            raise BudgetStop(_state(head, optimizer, epoch, history, best_loss, best_head, anchor_loss, stale, config,
                                    reference_head=initial_reference, best_epoch=best_epoch))
        epoch_head = {k: v.detach().clone() for k, v in head.state_dict().items()}
        epoch_optimizer = deepcopy(optimizer.state_dict())
        order = list(range(len(train_rows))); random.Random(config.seed + epoch).shuffle(order)
        try:
            head.train()
            for start in range(0, len(order), config.batch_size):
                if deadline is not None and time.time() >= deadline:
                    raise BudgetStop(_state(head, optimizer, epoch, history, best_loss, best_head, anchor_loss, stale, config,
                                            reference_head=initial_reference, best_epoch=best_epoch))
                indices = order[start:start + config.batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = _predict_batch(head, [train_features[i] for i in indices])
                losses = [_row_loss(z, train_rows[i], train_refs[i], config.kl_weight)[1] for z, i in zip(logits, indices, strict=True)]
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise FitError("non-finite batch loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), config.grad_clip, error_if_nonfinite=True)
                optimizer.step()
            if deadline is not None and time.time() >= deadline:
                raise BudgetStop(_state(head, optimizer, epoch, history, best_loss, best_head, anchor_loss, stale, config,
                                        reference_head=initial_reference, best_epoch=best_epoch))
            train_metrics = _metrics(head, train_rows, train_features, train_refs, config.kl_weight)
            if deadline is not None and time.time() >= deadline:
                raise BudgetStop(_state(head, optimizer, epoch, history, best_loss, best_head, anchor_loss, stale, config,
                                        reference_head=initial_reference, best_epoch=best_epoch))
            dev_metrics = _metrics(head, dev_rows, dev_features, dev_refs, config.kl_weight)
        except BudgetStop:
            head.load_state_dict(epoch_head); optimizer.load_state_dict(epoch_optimizer)
            raise BudgetStop(_state(head, optimizer, epoch, history, best_loss, best_head, anchor_loss, stale, config,
                                    reference_head=initial_reference, best_epoch=best_epoch))
        dev_loss = float(dev_metrics["teacher_loss"])
        is_best = dev_loss < best_loss
        if is_best:
            best_loss = dev_loss
            best_head = {k: v.detach().clone() for k, v in head.state_dict().items()}
            best_epoch = epoch
        relative = (anchor_loss - dev_loss) / max(abs(anchor_loss), 1e-12)
        significant = relative >= config.improvement_threshold
        if significant:
            anchor_loss, stale = dev_loss, 0
        else:
            stale += 1
        entry = dict(epoch=epoch, train=train_metrics, dev=dev_metrics,
                     significant_improvement=significant, significant_relative_improvement=relative,
                     significant_anchor_loss=anchor_loss, significant_stale_epochs=stale, best=is_best)
        history.append(entry)
        stopped = "early_stop" if stale >= config.patience else None
        checkpoint = _state(head, optimizer, epoch + 1, history, best_loss, best_head, anchor_loss, stale, config,
                            stopped, reference_head=initial_reference, best_epoch=best_epoch)
        if on_epoch is not None:
            on_epoch(checkpoint)
        if stopped:
            return checkpoint
    return _state(head, optimizer, config.max_epochs + 1, history, best_loss, best_head, anchor_loss, stale, config,
                  "reached_max_epochs", reference_head=initial_reference, best_epoch=best_epoch)


def load_best_head(head: torch.nn.Module, state: Mapping[str, Any]) -> torch.nn.Module:
    """Restore the lowest-development-loss head from a fit state."""
    head.load_state_dict(state["best_head_state"])
    return head


def evaluate_head(head: torch.nn.Module, rows: Sequence[Mapping[str, Any]],
                  features: Sequence[tuple[torch.Tensor, torch.Tensor]],
                  references: Sequence[torch.Tensor] | None = None,
                  kl_weight: float = .15) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a head and return aggregate metrics plus one prediction per row."""
    _validate_inputs(rows, features, "eval")
    refs = list(references) if references is not None else _frozen_reference(head, features)
    if len(refs) != len(rows):
        raise FitError("references must match evaluation rows")
    was_training = head.training
    head.train()
    predictions = []
    with torch.no_grad():
        for row, logits in zip(rows, [_predict_one(head, pair) for pair in features], strict=True):
            prediction = row["valid_moves"][int(logits.argmax().item())]
            predictions.append(dict(predicted=prediction,
                                    best_hit=prediction in row["best_actions"],
                                    exact_hit=prediction == row.get("action"),
                                    probabilities=logits.softmax(-1).detach().cpu().tolist()))
    metrics = _metrics(head, rows, features, refs, kl_weight)
    head.train(was_training)
    return metrics, predictions


def fit_head(initial_head: torch.nn.Module, train_rows: Sequence[Mapping[str, Any]],
             train_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
             dev_rows: Sequence[Mapping[str, Any]],
             dev_features: Sequence[tuple[torch.Tensor, torch.Tensor]],
             config: FitConfig | None = None, state: Mapping[str, Any] | None = None,
             on_epoch: Callable[[dict[str, Any]], None] | None = None,
             deadline: float | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parent-facing wrapper: fit and return ``(checkpoint_state, report)``."""
    checkpoint = fit(initial_head, train_rows, train_features, dev_rows, dev_features,
                     config=config, state=state, on_epoch=on_epoch, deadline=deadline)
    report = dict(next_epoch=checkpoint["next_epoch"], history=checkpoint["history"],
                  best_dev_teacher_loss=checkpoint["best_dev_teacher_loss"],
                  best_epoch=checkpoint.get("best_epoch", 0),
                  stopped=checkpoint.get("stopped"), config=checkpoint["config"])
    return checkpoint, report


"""Cached pointer-head optimization for the bounded training comparison."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
import random
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .head_fit import BudgetStop, FitConfig, FitError, _device, _predict_batch, _state, _validate_inputs


STAGES = ("early", "middle", "late")
SCREEN_WEIGHTS = (0.50, 0.35, 0.15)
METRIC_BATCH_SIZE = 256


@dataclass(frozen=True)
class Recipe:
    stage_weights: tuple[float, float, float] | None = None
    action_cost_weight: float = 0.0

    def validate(self):
        if not math.isfinite(self.action_cost_weight) or self.action_cost_weight < 0:
            raise FitError("Action cost weight must be finite and nonnegative")
        if self.stage_weights is not None:
            if (len(self.stage_weights) != len(STAGES)
                    or not all(math.isfinite(x) and x > 0 for x in self.stage_weights)
                    or not math.isclose(sum(self.stage_weights), 1.0, rel_tol=0, abs_tol=1e-9)):
                raise FitError("Stage weights must be three positive fractions summing to one")


def action_costs(row):
    """Return each legal move's normalized teacher value gap in legal order."""
    moves, best, values = row["valid_moves"], set(row["best_actions"]), row.get("action_values")
    if (not moves or len(moves) != len(set(moves)) or not best or not best.issubset(moves)
            or values is None or set(values) != set(moves)
            or not all(isinstance(value, (float, int)) and math.isfinite(value) for value in values.values())):
        raise FitError("Action costs require finite legal values and a legal best-action set")
    highest = max(values.values())
    span = highest - min(values.values())
    if not math.isfinite(span):
        raise FitError("Action value span must be finite")
    return [(highest - values[move]) / span if span and move not in best else 0.0 for move in moves]


def stage_row_weights(rows, stage_weights):
    """Give each stage its configured mass while keeping mean row weight one."""
    if stage_weights is None:
        return [1.0] * len(rows)
    counts = Counter(row.get("stage") for row in rows)
    if set(counts) != set(STAGES):
        raise FitError("Stage weighting requires examples of all three known stages")
    weights = {stage: len(rows) * fraction / counts[stage]
               for stage, fraction in zip(STAGES, stage_weights, strict=True)}
    return [weights[row["stage"]] for row in rows]


def screen_metrics(rows, predictions):
    """Compute the common, recipe-independent metrics used to screen candidates."""
    if not rows or len(rows) != len(predictions):
        raise FitError("Screening predictions must align with every development row")
    groups = {stage: [] for stage in STAGES}
    for row, prediction in zip(rows, predictions, strict=True):
        moves, best, probabilities = row["valid_moves"], row["best_actions"], prediction["probabilities"]
        chosen = prediction["predicted"]
        if (row["stage"] not in groups or chosen not in moves or len(probabilities) != len(moves)
                or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
                or not math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-5)):
            raise FitError("Invalid development prediction for screening")
        index = moves.index(chosen)
        if probabilities[index] != max(probabilities):
            raise FitError("Development prediction must select a maximum-probability legal move")
        mass = sum(p for move, p in zip(moves, probabilities, strict=True) if move in best)
        loss = -math.log(min(1.0, max(mass, 1e-45)))
        groups[row["stage"]].append((action_costs(row)[index], chosen in best, loss))
    stats = {}
    for stage, group in groups.items():
        n = len(group)
        if n == 0:
            raise FitError("Screening needs all three stages")
        costs, hits, losses = zip(*group, strict=True)
        stats[stage] = dict(n=n, mean_cost=math.fsum(costs) / n, best_rate=sum(hits) / n,
                            teacher_loss=math.fsum(losses) / n)
    return dict(R=sum(w * stats[stage]["mean_cost"] for stage, w in zip(STAGES, SCREEN_WEIGHTS, strict=True)),
                weighted_teacher_loss=sum(w * stats[stage]["teacher_loss"]
                                          for stage, w in zip(STAGES, SCREEN_WEIGHTS, strict=True)),
                stages=stats)


class _DeadlineReached(RuntimeError):
    pass


def _check_deadline(deadline):
    if deadline is not None and time.time() >= deadline:
        raise _DeadlineReached


def _pad(vectors, width):
    packed = pad_sequence(vectors, batch_first=True)
    return F.pad(packed, (0, width - packed.shape[1])) if packed.shape[1] != width else packed


@dataclass
class _Targets:
    valid: torch.Tensor
    best: torch.Tensor
    costs: torch.Tensor
    weights: torch.Tensor

    @property
    def width(self):
        return self.valid.shape[1]

    @classmethod
    def from_rows(cls, rows, recipe, device):
        width = max(len(row["valid_moves"]) for row in rows)
        target_masks, cost_values = [], []
        for row in rows:
            moves = row["valid_moves"]
            padding = width - len(moves)
            cost_values.append(action_costs(row) + [0.0] * padding)
            target_masks.append([move in row["best_actions"] for move in moves] + [False] * padding)
        return cls(
            torch.tensor([[i < len(row["valid_moves"]) for i in range(width)] for row in rows], device=device),
            torch.tensor(target_masks, device=device),
            torch.tensor(cost_values, dtype=torch.float32, device=device),
            torch.tensor(stage_row_weights(rows, recipe.stage_weights), dtype=torch.float32, device=device),
        )

    def select(self, indices):
        return _Targets(self.valid[indices], self.best[indices], self.costs[indices], self.weights[indices])


def _losses(logits, targets, reference, kl_weight, action_cost_weight):
    logp = logits.masked_fill(~targets.valid, -torch.inf).log_softmax(-1)
    teacher = (-torch.logsumexp(logp.masked_fill(~targets.best, -torch.inf), dim=-1)).clamp_min(0)
    # Every legal move being in the best set is an exact zero-loss boundary.
    teacher = teacher.masked_fill((targets.best == targets.valid).all(-1), 0)
    expected_cost = (logp.exp() * targets.costs).sum(-1)
    objective = teacher + action_cost_weight * expected_cost
    if kl_weight:
        kl = F.kl_div(logp.masked_fill(~targets.valid, 0), reference, reduction="none").sum(-1)
        total = objective + kl_weight * kl
    else:
        total = objective
    return teacher, objective, total


def _official_probabilities(head, features, width):
    probabilities = [head(q, k).softmax(-1) for q, k in features]
    return _pad(probabilities, width)


@torch.no_grad()
def predict(head, rows, features):
    """Predict by calling the real pointer forward once per cached record."""
    if not rows or len(rows) != len(features) or getattr(head, "temperature", 1.0) != 1.0:
        raise FitError("Prediction requires matching rows and temperature 1")
    was_training = head.training
    head.eval()
    try:
        width = max(len(row["valid_moves"]) for row in rows)
        predictions = []
        for begin in range(0, len(rows), METRIC_BATCH_SIZE):
            end = begin + METRIC_BATCH_SIZE
            probabilities = _official_probabilities(head, features[begin:end], width).cpu().tolist()
            for row, padded in zip(rows[begin:end], probabilities, strict=True):
                moves = row["valid_moves"]
                values = padded[:len(moves)]
                if not all(math.isfinite(value) for value in values):
                    raise FitError("Nonfinite development prediction")
                move = moves[max(range(len(moves)), key=values.__getitem__)]
                predictions.append(dict(predicted=move, best_hit=move in row["best_actions"],
                                        exact_hit=move == row.get("action"), probabilities=values))
        return predictions
    finally:
        head.train(was_training)


@torch.no_grad()
def _reference_probabilities(head, features, width):
    return torch.cat([_official_probabilities(head, features[begin:begin + METRIC_BATCH_SIZE], width)
                      for begin in range(0, len(features), METRIC_BATCH_SIZE)])


@torch.no_grad()
def _metrics(head, features, targets, reference, config, recipe, deadline=None):
    # Official pointer forward takes the decision query and one board's
    # options. Preserve that arithmetic for argmax and move probabilities.
    acc = torch.zeros(5, dtype=torch.float64, device=targets.valid.device)
    for begin in range(0, len(features), METRIC_BATCH_SIZE):
        _check_deadline(deadline)
        end = begin + METRIC_BATCH_SIZE
        sliced = slice(begin, end)
        batch = targets.select(sliced)
        vectors = [head(q, k) for q, k in features[sliced]]
        logits = _pad(vectors, targets.width)
        probabilities = _pad([vector.softmax(-1) for vector in vectors], targets.width)
        teacher, objective, total = _losses(logits, batch, reference[sliced] if reference is not None else None,
                                            config.kl_weight, recipe.action_cost_weight)
        index = probabilities.argmax(-1, keepdim=True)
        hits = batch.best.gather(-1, index)
        costs = batch.costs.gather(-1, index)
        acc += torch.stack((teacher.sum(dtype=torch.float64),
                            (objective * batch.weights).sum(dtype=torch.float64),
                            (total * batch.weights).sum(dtype=torch.float64),
                            hits.sum(dtype=torch.float64), costs.sum(dtype=torch.float64)))
    _check_deadline(deadline)
    teacher, objective, total, hits, cost = acc.cpu().tolist()
    if not all(math.isfinite(value) for value in (teacher, objective, total, cost)):
        raise FitError("Nonfinite head metrics")
    n = len(features)
    return dict(n=n, teacher_loss=teacher / n, objective=objective / n, total_loss=total / n,
                best_hits=int(hits), best_rate=hits / n, mean_action_cost=cost / n)


def _fit_inputs(head, rows, features, name):
    _validate_inputs(rows, features, name)
    device = _device(head)
    shape = features[0][0].shape
    if not all(q.dtype == k.dtype == torch.float32 and q.device == k.device == device
               and q.shape == shape for q, k in features):
        raise FitError(f"{name} features must be FP32 with a common width on the pointer head device")


def _clone_head(head):
    return {name: tensor.detach().clone() for name, tensor in head.state_dict().items()}


def fit(head, train_rows, train_features, dev_rows, dev_features, config: FitConfig,
        recipe: Recipe, state=None, on_epoch=None, deadline=None, target_train_hit=None):
    """Fit and checkpoint only complete epochs. Diagnostic targets replace patience."""
    config.validate()
    recipe.validate()
    if target_train_hit is not None and not (0 < target_train_hit <= 1):
        raise FitError("Diagnostic hit target must be in (0, 1]")
    if (not all(p.dtype == torch.float32 and p.requires_grad for p in head.parameters())
            or getattr(head, "temperature", 1.0) != 1.0):
        raise FitError("Expected a trainable FP32 head with temperature 1")
    _fit_inputs(head, train_rows, train_features, "train")
    _fit_inputs(head, dev_rows, dev_features, "dev")
    if train_features[0][0].shape != dev_features[0][0].shape:
        raise FitError("Train and development feature widths differ")

    device = _device(head)
    train_targets = _Targets.from_rows(train_rows, recipe, device)
    dev_targets = _Targets.from_rows(dev_rows, recipe, device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    head.train()
    if state is None:
        initial_reference = _clone_head(head)
    else:
        if (state["config"] != asdict(config) or state["recipe"] != asdict(recipe)
                or state["target_train_hit"] != target_train_hit):
            raise FitError("Resume configuration, objective, or diagnostic target changed")
        initial_reference = state["reference_head_state"]
    train_refs = dev_refs = None
    if config.kl_weight:
        reference = deepcopy(head).requires_grad_(False)
        reference.load_state_dict(initial_reference)
        train_refs = _reference_probabilities(reference, train_features, train_targets.width)
        dev_refs = _reference_probabilities(reference, dev_features, dev_targets.width)
        del reference

    if state is None:
        train = _metrics(head, train_features, train_targets, train_refs, config, recipe)
        dev = _metrics(head, dev_features, dev_targets, dev_refs, config, recipe)
        history = [dict(epoch=0, train=train, dev=dev, significant_improvement=True, best=True)]
        best_loss = anchor = dev["objective"]
        best_head = _clone_head(head)
        best_epoch = stale = 0
        next_epoch = 1
    else:
        head.load_state_dict(state["head_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        best_head = state["best_head_state"]
        history = deepcopy(state["history"])
        best_loss = state["best_dev_objective"]
        best_epoch = state["best_epoch"]
        anchor = state["significant_anchor_loss"]
        stale = state["significant_stale_epochs"]
        next_epoch = state["next_epoch"]
        if state["stopped"]:
            return state

    def checkpoint(next_epoch, stop_reason=None):
        saved = _state(head, optimizer, next_epoch, history, best_loss, best_head, anchor, stale, config,
                       stop_reason, reference_head=initial_reference, best_epoch=best_epoch)
        saved.update(best_dev_objective=best_loss, best_dev_teacher_loss=history[best_epoch]["dev"]["teacher_loss"],
                     recipe=asdict(recipe), target_train_hit=target_train_hit)
        return saved

    if target_train_hit is not None and history[-1]["train"]["best_rate"] >= target_train_hit:
        return checkpoint(next_epoch, "target_train_hit")
    if next_epoch > config.max_epochs:
        return checkpoint(next_epoch, "reached_max_epochs")

    for epoch in range(next_epoch, config.max_epochs + 1):
        epoch_head = _clone_head(head)
        epoch_optimizer = deepcopy(optimizer.state_dict())
        order = list(range(len(train_rows)))
        random.Random(config.seed + epoch).shuffle(order)
        gradient_norms = []
        try:
            for begin in range(0, len(order), config.batch_size):
                _check_deadline(deadline)
                batch_indices = order[begin:begin + config.batch_size]
                indices = torch.tensor(batch_indices, device=device)
                targets = train_targets.select(indices)
                optimizer.zero_grad(set_to_none=True)
                logits = _pad(_predict_batch(head, [train_features[index] for index in batch_indices]), targets.width)
                _, _, total = _losses(logits, targets, train_refs[indices] if train_refs is not None else None,
                                      config.kl_weight, recipe.action_cost_weight)
                loss = (total * targets.weights).mean()
                if not torch.isfinite(loss):
                    raise FitError("Nonfinite head optimization loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), config.grad_clip, error_if_nonfinite=True)
                gradient_norms.append(norm.detach())
                optimizer.step()
            train = _metrics(head, train_features, train_targets, train_refs, config, recipe, deadline)
            dev = _metrics(head, dev_features, dev_targets, dev_refs, config, recipe, deadline)
        except _DeadlineReached as error:
            head.load_state_dict(epoch_head)
            optimizer.load_state_dict(epoch_optimizer)
            optimizer.zero_grad(set_to_none=True)
            raise BudgetStop(checkpoint(epoch)) from error

        dev_loss = dev["objective"]
        is_best = dev_loss < best_loss
        if is_best:
            best_head = _clone_head(head)
            best_epoch, best_loss = epoch, dev_loss
        relative = (anchor - dev_loss) / max(abs(anchor), 1e-12)
        significant = relative >= config.improvement_threshold
        if significant:
            anchor, stale = dev_loss, 0
        else:
            stale += 1
        history.append(dict(epoch=epoch, train=train, dev=dev, best=is_best,
                            significant_improvement=significant, significant_relative_improvement=relative,
                            significant_anchor_loss=anchor, significant_stale_epochs=stale,
                            max_grad_norm=float(torch.stack(gradient_norms).max())))

        stop_reason = None
        if target_train_hit is not None and train["best_rate"] >= target_train_hit:
            stop_reason = "target_train_hit"
        elif target_train_hit is None and stale >= config.patience:
            stop_reason = "early_stop"
        elif epoch == config.max_epochs:
            stop_reason = "reached_max_epochs"
        if stop_reason or on_epoch is not None:
            saved = checkpoint(epoch + 1, stop_reason)
            if on_epoch is not None:
                on_epoch(saved)
            if stop_reason:
                return saved

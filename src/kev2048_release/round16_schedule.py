"""Advance the archived CE trajectory by one scheduled epoch."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
import math

import torch

from . import head_fit, improve_fit


START_LR = 8e-5
END_LR = 8e-6
START_EPOCH = 11
END_EPOCH = 30
TARGET_TRAIN_HIT = 1.0


def learning_rate(epoch):
    if type(epoch) is not int or not 1 <= epoch <= END_EPOCH:
        raise ValueError("The learning-rate schedule covers epochs 1 through 30")
    if epoch <= START_EPOCH:
        return START_LR
    if epoch == END_EPOCH:
        return END_LR
    fraction = (epoch - START_EPOCH) / (END_EPOCH - START_EPOCH)
    return START_LR + (END_LR - START_LR) * fraction


def state_equal(left, right):
    """Compare two serialized training states, including tensor metadata and values."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape
                and left.device == right.device and torch.equal(left, right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(state_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)) and type(left) is type(right):
        return len(left) == len(right) and all(state_equal(a, b) for a, b in zip(left, right, strict=True))
    return type(left) is type(right) and left == right


def _adam_steps(optim, expected, rate):
    groups, moments = optim["param_groups"], optim["state"]
    indices = [index for group in groups for index in group["params"]]
    if (not indices or len(indices) != len(set(indices)) or any(group["lr"] != rate for group in groups)
            or set(moments) != (set(indices) if expected else set())
            or any(float(entry["step"]) != expected for entry in moments.values())):
        raise ValueError("AdamW parameter groups, learning rate or step history differ from the completed epoch")


def advance(head, train_rows, train_features, dev_rows, dev_features, base_config, state, epoch,
            deadline=None, rate_fn=learning_rate):
    """Run one epoch with the original optimizer state and return a resumable save."""
    base_config.validate()
    recipe = improve_fit.Recipe()
    previous_epochs = [entry["epoch"] for entry in state["history"]]
    if (type(epoch) is not int or not 1 <= epoch <= base_config.max_epochs
            or state["next_epoch"] != epoch or previous_epochs != list(range(epoch))
            or state["stopped"] is not None or state["history"][-1]["train"]["best_rate"] >= TARGET_TRAIN_HIT):
        raise ValueError("The requested epoch does not continue a complete, active training state")
    canonical = asdict(base_config)
    if (not train_rows or base_config.kl_weight != 0 or state["config"] != canonical
            or state["recipe"] != asdict(recipe) or state["target_train_hit"] != TARGET_TRAIN_HIT):
        raise ValueError("Scheduled continuation requires the original CE configuration and training stop target")
    batch_steps = math.ceil(len(train_rows) / base_config.batch_size)
    prior_rate = state.get("applied_learning_rate", base_config.lr)
    if not math.isfinite(prior_rate) or prior_rate <= 0:
        raise ValueError("The saved learning rate is invalid")
    _adam_steps(state["optimizer_state"], batch_steps * (epoch - 1), prior_rate)

    rate = float(rate_fn(epoch))
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("The scheduled learning rate must be positive and finite")
    one_epoch = replace(base_config, lr=rate, max_epochs=epoch)
    working = deepcopy(state)
    working["config"] = asdict(one_epoch)
    for group in working["optimizer_state"]["param_groups"]:
        group["lr"] = rate
    try:
        result = improve_fit.fit(
            head, train_rows, train_features, dev_rows, dev_features, one_epoch, recipe,
            state=working, deadline=deadline, target_train_hit=TARGET_TRAIN_HIT,
        )
    except head_fit.BudgetStop as error:
        # The fit restores the head and optimizer to the start of the interrupted epoch.
        # The caller's canonical save also restores the previous epoch's learning rate.
        raise head_fit.BudgetStop(deepcopy(state)) from error

    terminal = result["history"][-1]
    if (result["next_epoch"] != epoch + 1 or terminal["epoch"] != epoch
            or result["history"][:-1] != state["history"]):
        raise ValueError("The scheduled call must complete exactly one new epoch")
    _adam_steps(result["optimizer_state"], batch_steps * epoch, rate)
    expected_stop = "target_train_hit" if terminal["train"]["best_rate"] >= TARGET_TRAIN_HIT else "reached_max_epochs"
    if result["stopped"] != expected_stop:
        raise ValueError("The scheduled epoch stopped for an unexpected reason")
    if expected_stop == "reached_max_epochs" and epoch < base_config.max_epochs:
        result["stopped"] = None
    result["config"] = canonical
    result["applied_learning_rate"] = rate
    return result

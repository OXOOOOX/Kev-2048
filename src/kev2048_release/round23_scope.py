"""Last-four-layer optimizer scope and preregistered three-to-five-epoch gate."""

import math
import re

import torch

from . import improve_lora, round22_lora_lr


LAYERS = (20, 21, 22, 23)
GATE_POLICY = dict(
    baseline_cost_tolerance=.01, baseline_severe_tolerance=2,
    improvement_cost=.005, improvement_severe=2,
    companion_cost_tolerance=.005, companion_severe_tolerance=1,
    stable_cost_range=.01, stable_severe_range=2,
    definition="At epoch3: baseline guards for all/64 AND (improvement versus mean epochs1-2 OR stable range epochs1-3)",
    purpose="Exploratory continuation to epoch5, not statistical significance or model promotion")


def layer(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if match is None:
        raise ValueError("Cannot identify adapter layer: " + name)
    return int(match.group(1))


def optimizer(model, config):
    model.requires_grad_(False)
    heads = [("head." + n, p) for n, p in model.head.named_parameters()]
    all_adapters = [("lm." + n, p) for n, p in model.lm.named_parameters()
                    if improve_lora._adapter_parameter(n)]
    if {layer(n) for n, _ in all_adapters} != set(range(24)):
        raise ValueError("Expected the original adapters in all 24 layers")
    adapters = [(n, p) for n, p in all_adapters if layer(n) in LAYERS]
    groups = []
    for named, lr in ((heads, config["head_lr"]), (adapters, config["adapter_lr"])):
        if not named:
            raise ValueError("Empty trainable group")
        for _, p in named:
            p.requires_grad_(True)
        groups.append(dict(params=[p for _, p in named], param_names=[n for n, _ in named], lr=lr))
    opt = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    round22_lora_lr.assert_optimizer(opt, config)
    scope = dict(layers=list(LAYERS), head_parameters=sum(p.numel() for _, p in heads),
                 adapter_parameters=sum(p.numel() for _, p in adapters), adapter_tensors=len(adapters),
                 frozen_adapter_parameters=sum(p.numel() for n, p in all_adapters if layer(n) not in LAYERS),
                 frozen_adapter_tensors=sum(layer(n) not in LAYERS for n, _ in all_adapters),
                 parameter_names=[g["param_names"] for g in groups])
    return opt, [p for _, p in heads], [p for _, p in adapters], scope


def restore_optimizer(opt, state, config):
    if [g.get("param_names") for g in state["param_groups"]] != [g["param_names"] for g in opt.param_groups]:
        raise ValueError("Resume optimizer parameter names or order differ from the last-four-layer scope")
    round22_lora_lr.restore_optimizer(opt, state, config)


def audit_gradients(model):
    norms = {i: [] for i in LAYERS}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise ValueError("Frozen parameter acquired a gradient: " + name)
        elif p.grad is None or not bool(torch.isfinite(p.grad).all()):
            raise ValueError("Selected parameter is missing a finite gradient: " + name)
        if improve_lora._adapter_parameter(name) and p.requires_grad:
            if layer(name) not in LAYERS:
                raise ValueError("An early adapter is trainable")
            norms[layer(name)].append(p.grad.detach().norm())
    values = {str(i): float(torch.stack(ns).norm()) for i, ns in norms.items()}
    if any(v <= 0 or not math.isfinite(v) for v in values.values()):
        raise ValueError("A selected layer has no finite nonzero gradient")
    return dict(layer_gradient_norms=values, frozen_parameters_have_no_gradients=True)


def adapter_changes(initial, current, require_updates=True):
    if initial.keys() != current.keys():
        raise ValueError("An existing adapter was removed or added")
    changed = [n for n, v in current.items() if not torch.equal(v, initial[n])]
    layers = sorted({layer(n) for n in changed})
    if any(i not in LAYERS for i in layers) or (require_updates and layers != list(LAYERS)):
        raise ValueError("Changed adapters do not match the last four layers")
    return dict(changed_adapter_tensors=len(changed), changed_adapter_layers=layers,
                frozen_adapter_tensors_unchanged=sum(layer(n) not in LAYERS for n in current),
                complete_adapter_tensors=len(current))


def continuation(history, baseline, policy=GATE_POLICY):
    if len(history) != 3 or [e["epoch"] for e in history] != [1, 2, 3]:
        raise ValueError("Continuation requires exactly the first three complete epochs")
    for entry in [baseline, *history]:
        for group, count in (("all", 256), ("64", 128)):
            m = entry["panel"][group]
            if m["rows"] != count or not math.isfinite(m["mean_cost"]) or not 0 <= m["strict_errors"] <= count:
                raise ValueError("Invalid development statistics at continuation gate")
    last = history[-1]["panel"]
    guards = {group: dict(
        cost=last[group]["mean_cost"] <= baseline["panel"][group]["mean_cost"] + policy["baseline_cost_tolerance"],
        severe=last[group]["strict_errors"] <= baseline["panel"][group]["strict_errors"] + policy["baseline_severe_tolerance"])
        for group in ("all", "64")}
    costs = [e["panel"]["all"]["mean_cost"] for e in history]
    severe = [e["panel"]["all"]["strict_errors"] for e in history]
    prior_cost, prior_severe = sum(costs[:2]) / 2, sum(severe[:2]) / 2
    improved_cost = (costs[2] <= prior_cost - policy["improvement_cost"]
                     and severe[2] <= prior_severe + policy["companion_severe_tolerance"])
    improved_severe = (severe[2] <= prior_severe - policy["improvement_severe"]
                       and costs[2] <= prior_cost + policy["companion_cost_tolerance"])
    stable = (max(costs) - min(costs) <= policy["stable_cost_range"]
              and max(severe) - min(severe) <= policy["stable_severe_range"])
    safe = all(v for group in guards.values() for v in group.values())
    extend = safe and (improved_cost or improved_severe or stable)
    return dict(extend_to_five=extend, target_epochs=5 if extend else 3,
                baseline_guards=guards, improved_cost=improved_cost, improved_severe=improved_severe,
                stable=stable, costs=costs, severe=severe, prior_mean_cost=prior_cost,
                prior_mean_severe=prior_severe, policy=policy,
                reason="extend: guarded improvement or stability" if extend else "stop: no guarded continuation signal")

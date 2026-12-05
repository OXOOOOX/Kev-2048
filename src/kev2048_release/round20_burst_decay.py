"""Lightweight paired test of short difficult-board replay and LR decay."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from . import experiment, improve, native, round18_fit as fit, round19_replay as pilot
from .data import digest, write
from .preparation import RunLock, identity
from .prepared_data import _atomic_jsonl


SHORT = Path("runs/round19-short-pilot-4k-20261124")
SEEDS = (96730100, 96731100)
ARMS = ("uniform_decay", "continuous5_decay", "burst5_decay")


def learning_rate(epoch):
    if type(epoch) is not int or not 1 <= epoch <= 10:
        raise ValueError("The pilot schedule covers epochs 1 through 10")
    if epoch <= 2:
        return 2e-5
    if epoch >= 6:
        return 2e-6
    return 2e-5 + (2e-6 - 2e-5) * (epoch - 2) / 4


def hard_fraction(arm, epoch):
    learning_rate(epoch)
    if arm not in ARMS:
        raise ValueError("Unknown paired pilot arm")
    return .05 if arm == "continuous5_decay" or arm == "burst5_decay" and epoch <= 2 else None


def _step_epoch(head, optimizer, data, seed, arm, epoch, hard):
    for group in optimizer.param_groups:
        group.update(lr=learning_rate(epoch), weight_decay=.02)
    order = pilot.schedule(4000, hard, hard_fraction(arm, epoch), seed, epoch)
    if len(order) != 5120 or set(order) != set(range(4000)):
        raise ValueError("Original training coverage changed")
    head.train()
    for start in range(0, 5120, 64):
        indices = order[start:start + 64]
        batch = fit.FullBatch(fit._choose(data[0], indices), fit._choose(data[1], indices))
        optimizer.zero_grad(set_to_none=True)
        loss = batch(head)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    if {int(s["step"]) for s in optimizer.state.values()} != {3150 + epoch * 80} or not math.isfinite(float(loss.detach())):
        raise ValueError("Invalid optimizer step boundary or nonfinite objective")


def _optimizer(head, state):
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-5, weight_decay=.02)
    optimizer.load_state_dict(deepcopy(state))
    return optimizer


def bind(out):
    previous = improve.read_json(SHORT / "result.json")
    short_plan = improve.read_json(SHORT / "plan.json")
    r19 = improve.read_json(Path("runs/round19-replay-pilot-4k-20261124/plan.json"))
    binding = improve.read_json(pilot.R18 / "fit/resolved-config.json")
    if previous["status"] != "completed" or previous["seed_B"]["status"] != "completed":
        raise ValueError("Both previous two-epoch pilot trajectories are required")
    paths = [Path(__file__), Path(pilot.__file__), Path(fit.__file__), SHORT / "result.json", SHORT / "plan.json",
             pilot.R18 / "fit/resolved-config.json", Path("runs/round19-replay-pilot-4k-20261124/plan.json"),
             pilot.R15 / "data/panel.jsonl", pilot.R15 / "review/features.json", pilot.R15 / "review/panel.features",
             Path(binding["sources"]["restored"]) / "data/train.jsonl"]
    for ref in short_plan["source_A_epoch2"].values():
        if digest(Path(ref["path"])) != ref["sha256"]:
            raise ValueError("A saved epoch2 continuation state changed")
        paths.append(Path(ref["path"]))
    ref = binding["source_e50"][str(SEEDS[1])]
    if digest(Path(ref["path"])) != ref["sha256"]:
        raise ValueError("B source epoch50 state changed")
    paths.extend([Path(ref["path"]), SHORT / "B-uniform-head.pt", SHORT / "B-hard05-head.pt"])
    plan = dict(version=1, role="lightweight fixed-endpoint exploratory comparison", seeds=list(SEEDS), arms=list(ARMS),
                hard_indices=r19["hard_indices"], original_training_rows=4000, rows_per_epoch=5120, batch_size=64,
                epochs=10, logical_updates_per_arm=800, learning_rates={str(e): learning_rate(e) for e in range(1, 11)},
                hard_fractions={arm: [hard_fraction(arm, e) for e in range(1, 11)] for arm in ARMS},
                phase2="reuse A actual epoch2 weights and AdamW; recreate B epoch2 and require saved-head equality",
                optimizer="retain all AdamW moments", weight_decay=.02, grad_clip=1,
                loss="ordinary teacher best-set CE", kl_weight=0, action_cost_weight=0, encoder_frozen=True,
                evaluation="256 fixed dev boards every two epochs; original 4k only at terminal",
                early_stop="two successive checks with dev128 cost +.05 or strict +8 exceeded",
                gate="R19 fixed endpoint10 gate plus retain epoch2 dev64 cost within +.005 and no more strict errors; epochs8/10 both meet dev quality guards",
                full_suite=False, independent_weight_replay=False, teacher_panel=False,
                final_test_seeds_used=0, fresh_games=0, input_sha256={str(p.resolve()): digest(p) for p in paths})
    plan["identity"] = identity(plan)
    improve.lock_json(out / "plan.json", plan)
    return plan, binding, previous, short_plan, r19


def initial_states(out, plan, binding, short_plan, data):
    states = {}
    for name, ref in short_plan["source_A_epoch2"].items():
        state = torch.load(ref["path"], map_location="cpu", weights_only=True)["state"]
        if state["epoch"] != 2 or {int(s["step"]) for s in state["optimizer_state"]["state"].values()} != {3310}:
            raise ValueError("A continuation is not the actual epoch2 optimizer boundary")
        states[SEEDS[0], name] = state
    seed = SEEDS[1]
    folder = out / "initial-B"
    folder.mkdir(exist_ok=True)
    ref = binding["source_e50"][str(seed)]
    source = torch.load(ref["path"], map_location="cpu", weights_only=True)["state"]
    for name, arm in (("uniform", "uniform_decay"), ("hard05", "continuous5_decay")):
        run_id = identity([plan["identity"], "initial-B", name])
        target = folder / name
        target.mkdir(exist_ok=True)
        state = experiment.load_fit_state(target, run_id)
        if state is None:
            head = fit._head(source["head_state"], "cuda")
            optimizer = _optimizer(head, source["optimizer_state"])
            for epoch in (1, 2):
                _step_epoch(head, optimizer, data, seed, arm, epoch, plan["hard_indices"])
            state = dict(epoch=2, head_state={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                         optimizer_state=optimizer.state_dict())
            experiment.save_fit_state(target, state, run_id)
        saved = torch.load(SHORT / f"B-{name}-head.pt", map_location="cpu", weights_only=True)["head_state"]
        if state["epoch"] != 2 or any(not torch.equal(saved[k], state["head_state"][k].cpu()) for k in saved):
            raise ValueError("Recreated B epoch2 differs from its previously saved pilot head")
        states[seed, name] = state
    return states


def _checked(folder, run_id):
    result = improve.read_json(folder / "result.json")
    if result is not None:
        if result["identity"] != run_id or result["status"] != "completed" or any(digest(folder / k) != v for k, v in result["files"].items()):
            raise ValueError("Pilot output identity or artifacts changed")
    return result


def trial(out, plan, seed, arm, start, early, baseline, data):
    folder = out / f"seed-{seed}" / arm
    folder.mkdir(parents=True, exist_ok=True)
    run_id = identity([plan["identity"], seed, arm])
    if existing := _checked(folder, run_id):
        return existing
    state = experiment.load_fit_state(folder, run_id) or start
    head = fit._head(state["head_state"], "cuda")
    optimizer = _optimizer(head, state["optimizer_state"])
    epoch, bad = state["epoch"], state.get("bad_checks", 0)
    history = state.get("history", []) if epoch > 2 else []
    if not history:
        history = [dict(epoch=2, panel=early["panel"], reused=True, lr=learning_rate(2))]
    started = time.monotonic()
    while epoch < 10 and bad < 2:
        epoch += 1
        _step_epoch(head, optimizer, data, seed, arm, epoch, plan["hard_indices"])
        if epoch % 2 == 0:
            panel, _ = pilot.panel_score(head, data)
            p, b = panel["128"], baseline["panel"]["128"]
            severe = p["mean_cost"] > b["mean_cost"] + .05 or p["strict_errors"] > b["strict_errors"] + 8
            bad = bad + 1 if severe else 0
            history.append(dict(epoch=epoch, panel=panel, lr=learning_rate(epoch), reused=False))
            experiment.save_fit_state(folder, dict(epoch=epoch, head_state=head.state_dict(), optimizer_state=optimizer.state_dict(),
                                                   history=history, bad_checks=bad), run_id)
            print(json.dumps(dict(seed=seed, arm=arm, epoch=epoch, dev64_cost=panel["64"]["mean_cost"],
                                  dev64_strict=panel["64"]["strict_errors"], dev128_cost=p["mean_cost"])), flush=True)
    elapsed = time.monotonic() - started
    values = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    torch.save(dict(identity=run_id, head_state=values, pilot_only=True), folder / "head.pt")
    saved = torch.load(folder / "head.pt", weights_only=True, map_location="cpu")["head_state"]
    if any(not torch.equal(saved[k], values[k]) for k in values):
        raise ValueError("Saved endpoint tensors differ")
    panel, predictions = pilot.panel_score(head, data)
    write(folder / "panel-predictions.json", predictions)
    records = fit.replay(head, data[0], data[1], list(range(4000)))
    _atomic_jsonl(folder / "train-predictions.jsonl", records)
    write(folder / "history.json", history)
    result = dict(status="completed", identity=run_id, seed=seed, arm=arm, completed_epochs=epoch,
                  logical_updates=epoch * 80, continuation_updates=(epoch - 2) * 80, elapsed_seconds=elapsed,
                  phase2=early, panel=panel, train=fit.aggregate(records, data[2], set(range(4000))), history=history,
                  early_stopped=bad >= 2, pilot_only=True, final_test_seeds_used=0)
    result["files"] = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file()}
    improve.lock_json(folder / "result.json", result)
    return result


def screen(result, control, baseline):
    assessment = pilot.assess(result, control, baseline)
    checks = assessment["checks"]
    early = result["phase2"]["panel"]["64"]
    checks["retain_epoch2_cost"] = result["panel"]["64"]["mean_cost"] <= early["mean_cost"] + .005
    checks["retain_epoch2_strict"] = result["panel"]["64"]["strict_errors"] <= early["strict_errors"]
    tail = [v["panel"] for v in result["history"] if v["epoch"] in (8, 10)]
    checks["last_two_quality_checks"] = len(tail) == 2 and all(
        p["64"]["mean_cost"] <= baseline["panel"]["64"]["mean_cost"] - .01
        and p["64"]["strict_errors"] <= baseline["panel"]["64"]["strict_errors"] - 2
        and p["128"]["mean_cost"] <= baseline["panel"]["128"]["mean_cost"] + .01
        and p["128"]["strict_errors"] <= baseline["panel"]["128"]["strict_errors"] + 2 for p in tail)
    assessment["worth_confirmation"] = all(checks.values())
    return assessment


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        plan, binding, previous, short_plan, r19 = bind(out)
        if completed := _checked(out, plan["identity"]):
            return completed
        native.configure(SimpleNamespace(device="cuda", threads=2))
        data = pilot.load_data(r19, binding)
        starts = initial_states(out, plan, binding, short_plan, data)
        trials, screening = {}, {}
        for seed, key in zip(SEEDS, ("seed_A", "seed_B"), strict=True):
            baseline = previous[key]["baseline"]
            arms = {}
            for arm in ARMS:
                source = "uniform" if arm == "uniform_decay" else "hard05"
                arms[arm] = trial(out, plan, seed, arm, starts[seed, source], previous[key]["trials"][source], baseline, data)
            trials[str(seed)] = dict(baseline=baseline, arms=arms)
            screening[str(seed)] = {arm: screen(arms[arm], arms["uniform_decay"], baseline) for arm in ARMS[1:]}
        result = dict(status="completed", identity=plan["identity"], trials=trials, screening=screening,
                      paired_candidates=[arm for arm in ARMS[1:] if all(screening[str(s)][arm]["worth_confirmation"] for s in SEEDS)],
                      verification_level="pilot", full_suite_run=False, independent_weight_replay=False,
                      fresh_games=0, final_test_seeds_used=0, promoted=False)
        result["files"] = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*") if p.is_file() and p.name != "run.lock"}
        improve.lock_json(out / "result.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps(dict(status=result["status"], paired_candidates=result["paired_candidates"])), flush=True)


if __name__ == "__main__":
    main()

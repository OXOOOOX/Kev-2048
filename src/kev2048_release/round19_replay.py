"""Small, matched-budget pilot of difficult-board replay within the original 4k."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from . import experiment, feature_cache, improve, improve_fit, native, round15_review, round18_fit as fit
from .data import digest, read, write
from .preparation import RunLock, identity
from .prepared_data import _atomic_jsonl


R18 = Path("runs/round18-hard-fit-4k-20261124")
R15 = Path("runs/round15-selection-learnability-20261124")
SEED = 96730100
EPOCH_SIZE = 5120
ARMS = {"uniform": None, "hard10": .10, "hard20": .20}


def schedule(n, hard, fraction, seed, epoch, size=EPOCH_SIZE):
    """Keep every original row, then supplement to an equal-size shuffled epoch."""
    hard = sorted(set(hard))
    if not hard or not set(hard).issubset(range(n)) or len(hard) == n or size < n:
        raise ValueError("Replay needs nonempty hard/ordinary pools and full original coverage")

    def draw(pool, count, offset):
        rng = random.Random(seed + epoch * 1009 + offset)
        output = []
        while len(output) < count:
            order = list(pool)
            rng.shuffle(order)
            output.extend(order[:count - len(output)])
        return output

    extra = size - n
    if fraction is None:
        supplement = draw(range(n), extra, 11)
    else:
        target = round(size * fraction)
        hard_extra = target - len(hard)
        if not 0 <= hard_extra <= extra:
            raise ValueError("Requested hard fraction cannot preserve complete original coverage")
        ordinary = sorted(set(range(n)) - set(hard))
        supplement = draw(hard, hard_extra, 17) + draw(ordinary, extra - hard_extra, 23)
    result = list(range(n)) + supplement
    random.Random(seed + epoch * 1013 + 31).shuffle(result)
    return result


def assess(candidate, control, baseline):
    """Exploratory gate only: require actual dev correction plus training retention."""
    after, before, uniform = candidate["panel"], baseline["panel"], control["panel"]
    ordinary, original = candidate["train"]["ordinary"], baseline["train"]["ordinary"]
    checks = dict(
        full_budget=candidate["completed_epochs"] == 10,
        lower_dev64_cost=after["64"]["mean_cost"] <= before["64"]["mean_cost"] - .01,
        fewer_dev64_strict=after["64"]["strict_errors"] <= before["64"]["strict_errors"] - 2,
        beats_control_cost=after["64"]["mean_cost"] <= uniform["64"]["mean_cost"],
        beats_control_strict=after["64"]["strict_errors"] <= uniform["64"]["strict_errors"],
        dev128_cost_guard=after["128"]["mean_cost"] <= before["128"]["mean_cost"] + .01,
        dev128_strict_guard=after["128"]["strict_errors"] <= before["128"]["strict_errors"] + 2,
        ordinary_hit_guard=ordinary["best_hits"] >= original["best_hits"] - 40,
        ordinary_cost_guard=ordinary["mean_normalized_cost"] <= original["mean_normalized_cost"] + .01,
    )
    return dict(worth_confirmation=all(checks.values()), checks=checks)


def bind(out):
    binding = improve.read_json(R18 / "fit/resolved-config.json")
    population = improve.read_json(R18 / "population/result.json")
    row_path = R18 / "population/rows.jsonl"
    if digest(row_path) != population["files"]["rows.jsonl"]:
        raise ValueError("Audited difficult-board inventory changed")
    hard = [r["index"] for r in read(row_path) if r["group"] == "hard" and r["teacher_audit"]["stable_best_set"]]
    if len(hard) != 103:
        raise ValueError("Expected all 103 cross-depth-stable difficult training boards")
    source = binding["source_e50"][str(SEED)]
    if digest(Path(source["path"])) != source["sha256"]:
        raise ValueError("Actual source epoch50 state changed")
    paths = [R18 / "fit/resolved-config.json", R18 / "population/result.json", row_path,
             R18 / f"fit/seed-{SEED}/source/predictions.jsonl", R18 / "subsets.json", R18 / "fit-plan.json",
             R15 / "data/panel.jsonl", R15 / "review/features.json", R15 / "review/panel.features",
             Path(binding["sources"]["restored"]) / "data/train.jsonl", Path(source["path"]),
             Path(__file__), Path(__file__).with_name("round18_fit.py")]
    plan = dict(version=1, role="exploratory pilot; no gameplay promotion", seed=SEED,
                original_train_rows=4000, hard_indices=hard, arms=ARMS,
                rows_per_epoch=EPOCH_SIZE, batch_size=64, epochs=10, updates_per_arm=800,
                lr=2e-5, weight_decay=.02, grad_clip=1, loss="ordinary teacher best-set CE",
                kl_weight=0, action_cost_weight=0, feature_training=False,
                optimizer="retain actual epoch50 AdamW state; same common new lr for all arms",
                source=source, full_original_coverage_every_epoch=True, check_every_epochs=2,
                early_stop="two successive panel checks with max128 cost +.05 or strict errors +8 exceeded",
                endpoint="actual terminal; no best epoch search",
                validation="sampler/gate tests and endpoint save hash; no full suite or independent weight replay",
                panel_rows=256, teacher_panel_evaluated=0, fresh_games=0, final_test_seeds_used=0,
                input_sha256={str(p.resolve()): digest(p) for p in paths})
    plan["identity"] = identity(plan)
    improve.lock_json(out / "plan.json", plan)
    return plan, binding


def load_data(plan, binding):
    split = improve.read_json(R18 / "subsets.json")
    old_plan = improve.read_json(R18 / "fit-plan.json")
    rows, features, _ = fit._training_only(binding, split, old_plan)
    hard = plan["hard_indices"]
    train_groups = dict(hard=hard, ordinary=sorted(set(range(4000)) - set(hard)),
                        max64=[i for i, r in enumerate(rows) if r["max_tile"] == 64],
                        non64=[i for i, r in enumerate(rows) if r["max_tile"] != 64], all=list(range(4000)))
    panel = read(R15 / "data/panel.jsonl")
    metadata = improve.read_json(R15 / "review/features.json")
    panel_features, error = feature_cache.read_features(
        R15 / "review/panel.features", metadata["key"], [len(r["valid_moves"]) for r in panel], 1024, "cuda")
    if error or len(panel) != 256 or digest(R15 / "review/panel.features") != metadata["file_sha256"]:
        raise ValueError(f"Cached development panel changed: {error}")
    reserved = improve.read_json(Path("runs/preparation-20261123/plan.json"))["seeds"]["final_test"]
    if (len(set(reserved)) != 500 or identity(reserved) != binding["final_test_seed_list_sha256"]
            or any(r["episode_seed"] in reserved for r in rows + panel)
            or any(r["split"] != "train" for r in rows)
            or {identity(r["d4_canonical"]) for r in rows} & {identity(r["d4_canonical"]) for r in panel}
            or {r["episode_seed"] for r in rows} & {r["episode_seed"] for r in panel}):
        raise ValueError("Training, development or final-test partition overlaps")
    return rows, fit._feature_view(features, "cuda"), train_groups, panel, panel_features


def panel_score(head, data):
    predictions = improve_fit.predict(head, data[3], data[4])
    return round15_review.score(data[3], predictions), predictions


def trial(out, name, fraction, plan, source, data, baseline):
    folder = out / name
    folder.mkdir(exist_ok=True)
    run_id = identity([plan["identity"], name])
    if (folder / "result.json").exists():
        result = improve.read_json(folder / "result.json")
        if result["identity"] != run_id or any(digest(folder / k) != v for k, v in result["files"].items()):
            raise ValueError("A completed pilot artifact changed")
        return result
    rows, features, groups, _, _ = data
    head = fit._head(source["head_state"], "cuda")
    optimizer = torch.optim.AdamW(head.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    optimizer.load_state_dict(deepcopy(source["optimizer_state"]))
    for group in optimizer.param_groups:
        group.update(lr=plan["lr"], weight_decay=plan["weight_decay"])
    history, epoch, bad_checks = [], 0, 0
    resumed = experiment.load_fit_state(folder, run_id)
    if resumed:
        head.load_state_dict(resumed["head_state"])
        optimizer.load_state_dict(resumed["optimizer_state"])
        history, epoch, bad_checks = resumed["history"], resumed["epoch"], resumed["bad_checks"]
    started = time.monotonic()
    hard_set = set(plan["hard_indices"])
    while epoch < plan["epochs"] and bad_checks < 2:
        epoch += 1
        indices = schedule(len(rows), plan["hard_indices"], fraction, plan["seed"], epoch)
        if len(indices) != EPOCH_SIZE or set(indices) != set(range(4000)):
            raise ValueError("An epoch lost original training coverage")
        head.train()
        for start in range(0, len(indices), plan["batch_size"]):
            selected = indices[start:start + plan["batch_size"]]
            batch = fit.FullBatch(fit._choose(rows, selected), fit._choose(features, selected))
            optimizer.zero_grad(set_to_none=True)
            loss = batch(head)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), plan["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
        steps = {int(state["step"]) for state in optimizer.state.values()}
        if steps != {3150 + epoch * 80} or not math.isfinite(float(loss.detach())):
            raise ValueError("Optimizer steps or loss are invalid")
        if epoch % plan["check_every_epochs"] == 0:
            scores, _ = panel_score(head, data)
            base128, now128 = baseline["panel"]["128"], scores["128"]
            bad = (now128["mean_cost"] > base128["mean_cost"] + .05
                   or now128["strict_errors"] > base128["strict_errors"] + 8)
            bad_checks = bad_checks + 1 if bad else 0
            history.append(dict(epoch=epoch, updates=epoch * 80, panel=scores,
                                hard_draws_this_epoch=sum(i in hard_set for i in indices), bad_checks=bad_checks))
            experiment.save_fit_state(folder, dict(epoch=epoch, history=history, bad_checks=bad_checks,
                                                   head_state=head.state_dict(), optimizer_state=optimizer.state_dict()), run_id)
            write(folder / "history.json", history)
            print(json.dumps(dict(arm=name, epoch=epoch, dev64_cost=scores["64"]["mean_cost"],
                                  dev64_strict=scores["64"]["strict_errors"], dev128_cost=now128["mean_cost"])), flush=True)
    elapsed = time.monotonic() - started
    actual = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    torch.save(dict(identity=run_id, head_state=actual, pilot_only=True), folder / "head.pt")
    loaded = torch.load(folder / "head.pt", weights_only=True, map_location="cpu")
    if any(not torch.equal(actual[k], loaded["head_state"][k]) for k in actual):
        raise ValueError("Saved pilot head differs from the endpoint")
    scores, predictions = panel_score(head, data)
    write(folder / "panel-predictions.json", predictions)
    records = fit.replay(head, rows, features, groups["all"])
    _atomic_jsonl(folder / "train-predictions.jsonl", records)
    result = dict(status="completed", identity=run_id, arm=name, completed_epochs=epoch,
                  updates=epoch * 80, optimizer_steps=3150 + epoch * 80, elapsed_seconds=elapsed,
                  early_stopped=bad_checks >= 2, panel=scores,
                  train=fit.aggregate(records, groups, set(range(4000))), final_test_seeds_used=0,
                  pilot_only=True, endpoint_reload_tensor_equal=True)
    result["files"] = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file()}
    improve.lock_json(folder / "result.json", result)
    return result


def run(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        plan, binding = bind(out)
        if (out / "result.json").exists():
            result = improve.read_json(out / "result.json")
            if result["identity"] != plan["identity"]:
                raise ValueError("Completed pilot plan changed")
            for name, checksum in result["files"].items():
                if digest(out / name) != checksum:
                    raise ValueError(f"Completed pilot artifact changed: {name}")
            return result
        native.configure(SimpleNamespace(device="cuda", threads=2))
        data = load_data(plan, binding)
        source = torch.load(plan["source"]["path"], map_location="cpu", weights_only=True)
        if source["identity"] != plan["source"]["identity"] or source["state"]["history"][-1]["epoch"] != 50:
            raise ValueError("Pilot source is not the real epoch50 state")
        source = source["state"]
        base_head = fit._head(source["head_state"], "cuda")
        scores, _ = panel_score(base_head, data)
        records = read(R18 / f"fit/seed-{SEED}/source/predictions.jsonl")
        baseline = dict(panel=scores, train=fit.aggregate(records, data[2], set(range(4000))))
        if scores["64"]["hits"] != 56 or scores["128"]["hits"] != 60:
            raise ValueError("Source development check differs from archived epoch50")
        improve.lock_json(out / "baseline.json", baseline)
        results = {name: trial(out, name, ratio, plan, source, data, baseline) for name, ratio in ARMS.items()}
        decision = {name: assess(value, results["uniform"], baseline) for name, value in results.items() if name != "uniform"}
        files = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*") if p.is_file() and p.name != "run.lock"}
        result = dict(status="completed", identity=plan["identity"], baseline=baseline, trials=results,
                      screening=decision, verification_level="pilot", files=files,
                      no_full_test_suite_run=True, no_independent_head_replay=True,
                      final_test_seeds_used=0, fresh_games=0, teacher_panel_evaluated=0, promoted=False)
        improve.lock_json(out / "result.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps(dict(status=result["status"], screening=result["screening"])), flush=True)


if __name__ == "__main__":
    main()

"""Compare teacher-only and mixed 4k training on unseen teacher boards and openings."""

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, improve, round8_retest
from .data import digest, read
from .game import d4, flatten
from .preparation import ROOT, Budget, RunLock, identity, load_plan, runtime_identity
from .prepared_data import _historical_canonicals, stage_for
from .round6_order import artifacts
from .round7_scale import PATHS


ARM = "teacher-4000-kl0"
CONTROL = "scale-4000-kl0"
SEEDS = tuple(range(2711239100, 2711239110))
TRAIN = dict(early=1200, middle=1200, late=1600)
PANEL = dict(early=300, middle=300, late=400)


def protocol(baseline, base_lock):
    prep = load_plan(Path(base_lock["config"]["preparation"]))
    reserved = set().union(*prep["seeds"].values())
    historical = {r["episode_seed"] for split in ("train", "dev")
                  for r in read(ROOT / "data" / "stock_scale" / (split + ".jsonl"))}
    for seed in SEEDS:
        if seed in reserved or seed in historical or seed in base_lock["game_seeds"]:
            raise ValueError("Fresh gameplay openings overlap previous uses or reservations")
    if (len(set(prep["seeds"]["final_test"])) != 500 or base_lock["arm"] != CONTROL
            or base_lock["training_recipe"]["seed"] != 96730100 or base_lock["training_recipe"]["kl_weight"] != 0):
        raise ValueError("Expected the complete mixed 4k KL-zero control and reserved final seeds")
    plan = dict(schema_version=1, arm=ARM, baseline_arm=CONTROL, baseline_run=str(baseline),
                baseline_identity=base_lock["identity"], baseline_result_sha256=digest(baseline / "result.json"),
                training_recipe=base_lock["training_recipe"], train_source="teacher", train_stages=TRAIN,
                panel_stages=PANEL, teacher_depth=3, training_teacher_seeds=prep["seeds"]["train/teacher"][:240],
                panel_teacher_seeds=prep["seeds"]["dev/teacher"][80:140], game_seeds=list(SEEDS),
                early_stopping="original fixed 2000 mixed development boards",
                comparisons=["teacher best-action hits and normalized cost by stage",
                             "paired 128/256/512 reach and game scores on ten new openings per head"],
                final_test_seed_list_sha256=identity(prep["seeds"]["final_test"]), final_test_seeds_used=0)
    plan["identity"] = identity(plan)
    return plan


def dataset_summary(train, panel, mixed, master, dev, plan):
    def canonical(row):
        return d4(flatten(row["board"]))

    def describe(rows, quotas, allowed):
        stages = Counter()
        boards = set()
        by_seed = defaultdict(list)
        for row in rows:
            board = flatten(row["board"])
            key = d4(board)
            seed = row["episode_seed"]
            if (key in boards or row["source_policy"] != "teacher" or row["source_action"] not in row["best_actions"]
                    or not row["source_best_hit"] or row["teacher_identity"]["depth"] != 3
                    or row["stage"] != stage_for(board) or key != tuple(row["d4_canonical"])):
                raise ValueError("Teacher dataset has a duplicate, invalid action, stage, or provenance")
            stages[row["stage"]] += 1
            boards.add(key)
            by_seed[seed].append(row["ply"])
        if stages != quotas or not set(by_seed) <= set(allowed):
            raise ValueError("Teacher dataset violates the fixed stage counts or teacher seed pool")
        for plies in by_seed.values():
            turns = sorted(plies)
            if len(turns) > 20 or any(y-x < 5 for x, y in zip(turns, turns[1:])):
                raise ValueError("Teacher dataset exceeds the archived per-game sampling limits")
        return boards, set(by_seed), dict(rows=len(rows), stages=dict(stages), games=len(by_seed),
                                         max_rows_per_game=max(map(len, by_seed.values())))

    t, ts, train_stats = describe(train, TRAIN, plan["training_teacher_seeds"])
    p, ps, panel_stats = describe(panel, PANEL, plan["panel_teacher_seeds"])
    m = {canonical(r) for r in mixed}
    master_boards = {canonical(r) for r in master}
    prior_fit = master_boards | m
    original_dev = {canonical(r) for r in dev}
    historical = _historical_canonicals()
    if (t & (p | original_dev | historical) or p & (prior_fit | original_dev | historical)
            or ps & (ts | {r["episode_seed"] for r in [*master, *mixed, *dev]})
            or ts & {r["episode_seed"] for r in dev} or (ts | ps) & set(SEEDS)):
        raise ValueError("Teacher training, checkpoint selection or independent evaluation overlap")
    return dict(train=train_stats, panel=panel_stats, stage_sequence_matches_control=(
                    [r["stage"] for r in train] == [r["stage"] for r in mixed]),
                train_vs_mixed4k_d4_overlap=len(t & m), train_vs_master8k_d4_overlap=len(t & master_boards),
                panel_vs_both_training_or_early_stopping_d4_overlap=0, train_vs_early_stopping_d4_overlap=0,
                new_game_seeds_used_by_teacher_or_previous_splits=0)


def training_inputs(out, baseline, base_lock, plan):
    from . import round10_data, round10_fit

    control_result = round8_retest.check_archive(baseline)
    control = experiment.completed_trial(baseline / "training", base_lock["identity"])
    if (control != control_result["training"] or control["arm"] != CONTROL or control["train_rows"] != 4000
            or control["hyperparameters"] != plan["training_recipe"] or control_result["candidate_games"] != 10
            or base_lock["identity"] != identity({k:v for k,v in base_lock.items() if k != "identity"})):
        raise ValueError("Archived control checkpoint and training recipe differ")
    config = base_lock["config"]
    original = Path(base_lock["source_run"])
    prior = improve.read_json(original / "resolved-config.json")
    snapshot, frozen = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    frozen["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    if frozen != base_lock["frozen_files"] or prior["runtime"] != runtime_identity():
        raise ValueError("Frozen model initialization or training runtime differs from the control")
    improve.check_inputs_unchanged(prior, snapshot)
    data = out / "data"
    manifest = improve.read_json(data / "manifest.json")
    data_plan = improve.read_json(data / "plan.json")
    if (not manifest or manifest["status"] != "completed" or manifest["final_test_seeds_used"] != 0
            or manifest["identity"] != identity({k: v for k, v in manifest.items() if k != "identity"})
            or manifest["plan_sha256"] != digest(data / "plan.json")
            or data_plan["train_reused_seeds"] + data_plan["train_new_seeds"] != plan["training_teacher_seeds"]
            or data_plan["panel_seeds"] != plan["panel_teacher_seeds"] or data_plan["gameplay_seeds"] != plan["game_seeds"]
            or manifest["final_test_seed_list_sha256"] != plan["final_test_seed_list_sha256"]):
        raise ValueError("Expected the complete pure-teacher datasets")
    dataset = Path(config["data"])
    train, panel = read(data / "train.jsonl"), read(data / "panel.jsonl")
    dev = read(dataset / "dev.jsonl")
    mixed = read(original / "data" / "train-4000.jsonl")
    audit = dataset_summary(train, panel, mixed, read(dataset / "train.jsonl"), dev, plan)
    data_files = {name:digest(data / name) for name in ("train.jsonl", "panel.jsonl")}
    if (any(manifest["files"][k] != sha for k, sha in data_files.items()) or len(dev) != 2000
            or len(mixed) != 4000 or digest(dataset / "dev.jsonl") != prior["data_files"]["dev.jsonl"]):
        raise ValueError("Published teacher file hashes or early-stopping inputs differ")
    improve.lock_json(out / "data-check.json", audit)
    resolved = dict(schema_version=1, arm=ARM, config=config, source_run=str(original),
                    baseline_run=str(baseline), baseline_identity=base_lock["identity"],
                    baseline_result_sha256=plan["baseline_result_sha256"], plan_identity=plan["identity"],
                    training_recipe=plan["training_recipe"], initial_head_sha256=control["initial_head_sha256"],
                    frozen_files=frozen, data_files=data_files, data_manifest_sha256=digest(data / "manifest.json"),
                    dev_file_sha256=prior["data_files"]["dev.jsonl"], train_rows=4000, dev_rows=2000, panel_rows=1000,
                    game_seeds=list(SEEDS), final_test_seeds_used=0,
                    implementation_sha256={**base_lock["training_implementation"],
                        **{Path(f).name:digest(Path(f)) for f in (__file__, round10_fit.__file__, round10_data.__file__)}})
    resolved["identity"] = identity(resolved)
    return resolved, prior, snapshot


def run(baseline, out, *, resume=False, plan_only=False, training_only=False):
    baseline, out = Path(baseline).resolve(), Path(out).resolve()
    base_lock = improve.read_json(baseline / "resolved-config.json")
    if not base_lock:
        raise ValueError("Missing the mixed KL-zero control")
    config = base_lock["config"]
    sources = [baseline, Path(base_lock["source_run"]), *(Path(config[k]) for k in PATHS)]
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in sources):
        raise ValueError("Use a separate teacher-comparison output directory")
    if resume and not (out / "plan.json").is_file():
        raise ValueError("Resume requires a previously recorded comparison plan")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        if not resume and any(p.name not in {"run.lock", "data"} for p in out.iterdir()):
            raise ValueError("An existing comparison requires --resume")
        plan = protocol(baseline, base_lock)
        improve.lock_json(out / "plan.json", plan)
        if plan_only:
            return dict(status="planned", game_seeds=list(SEEDS), final_test_seeds_used=0)
        from . import native, round10_data, round10_fit

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        with Budget(Path(config["preparation"]), "round10-teacher:" + identity(str(out))[:12], 16*3600) as budget:
            events = experiment.Events(out)
            previous = improve.read_json(out / "result.json")
            if previous and artifacts(out) != previous["artifacts"]:
                raise ValueError("Completed teacher-comparison evidence changed")
            if not (out / "data" / "manifest.json").exists():
                round10_data.prepare(out / "data", Path(config["preparation"]), Path(base_lock["source_run"]),
                                     deadline=budget.deadline)
            resolved, prior, snapshot = training_inputs(out, baseline, base_lock, plan)
            improve.lock_json(out / "resolved-config.json", resolved)
            if not previous:
                native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
            training = round10_fit.train(out, resolved, events, budget.deadline)
            candidate = dict(round8_retest.candidate_for(out, training), id=ARM)
            improve.lock_json(out / "candidate.json", dict(identity=resolved["identity"], candidate=candidate,
                                                          final_test_seeds_used=0))
            if training_only:
                return dict(status="training_completed", best_epoch=training["best_epoch"], final_test_seeds_used=0)
            gc.collect()
            from . import round10_games

            improve.lock_json(out / "evaluation-code.json", {m.__name__:digest(Path(m.__file__))
                                                           for m in (round10_fit, round10_games)})
            panel = round10_fit.evaluate_panel(out, resolved, events, budget.deadline)
            if (not panel or panel["status"] != "completed" or panel["identity"] != resolved["identity"]
                    or panel["rows"] != 1000 or panel["final_test_seeds_used"] != 0):
                raise ValueError("Independent teacher panel evaluation is incomplete")
            gc.collect()
            games = round10_games.run(config, baseline, out, candidate, out / "gameplay", budget.deadline)
            if (games.get("status") != "completed" or games["fresh_games"] != 20 or games["reference_games_reused"] != 0
                    or games["final_test_seeds_used"] != 0 or set(games["results"]) != {ARM, CONTROL}
                    or any([r["seed"] for r in records] != list(SEEDS) for records in games["results"].values())):
                raise ValueError("Expected two independently played ten-game arms on the new openings")
            improve.check_inputs_unchanged(prior, snapshot)
            round8_retest.check_archive(baseline)
            result = dict(status="completed", identity=resolved["identity"], baseline_arm=CONTROL, arm=ARM,
                          training=training, data_check="data-check.json", panel="panel/result.json",
                          panel_result_sha256=digest(out / "panel" / "result.json"), gameplay="gameplay/result.json",
                          fresh_games=20, final_test_seeds_used=0, artifacts=artifacts(out))
            improve.lock_json(out / "result.json", result)
            if not previous:
                events.emit("completed", status="completed", games=20)
            return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run(args.baseline, args.out, resume=args.resume, plan_only=args.plan_only, training_only=args.training_only)
    print(json.dumps({k:result[k] for k in ("status", "best_epoch", "fresh_games", "game_seeds", "final_test_seeds_used") if k in result}))

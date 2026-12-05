"""Paired fresh development openings for the original and on-policy 4k heads."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, gameplay, improve, round7_games as scale, round10_games, round12_games
from .assets import FILES
from .data import digest, read
from .preparation import Budget, ROOT, RunLock, identity, load_plan
from .staged_gameplay import read_object


ARMS = (round12_games.CONTROL, round12_games.ARM)
SEEDS = list(range(2911239200, 2911239230))
SCREEN = 10
RULE = {
    "score": "median(candidate_score - reference_score) over the ten paired openings > 0",
    "conversion": "among openings where both reach 128, candidate reaches 256 at least as often",
    "no_common_128": "require strictly more candidate games reaching 256 across all ten",
    "extend": "score and conversion must both pass; reach of 512 is a reported secondary outcome",
}


def screen_decision(cohort):
    paired = cohort["paired"]
    common = paired["common_eligible_conversions"]["128-to-256"]
    score_pass = paired["score_median_difference"] > 0
    if common["eligible_games"]:
        conversion_pass = common["candidate_successes"] >= common["reference_successes"]
        conversion_basis = "common_128_openings"
    else:
        conversion_pass = paired["thresholds"]["256"]["delta_count"] > 0
        conversion_basis = "total_reach_256_no_common_128"
    return dict(score_pass=score_pass, conversion_pass=conversion_pass, conversion_basis=conversion_basis,
                extend=score_pass and conversion_pass)


def _source(root, arm, files):
    result = read_object(root / "result.json")
    proof = read_object(root / "verification.json")
    expected = (proof["primary_result_sha256"] if arm == ARMS[0] else proof["evidence_sha256"]["result.json"])
    scale._pin(files, root / "result.json", expected)
    for name in ("resolved-config.json", "candidate.json", "training/result.json", "gameplay/resolved-config.json",
                 "gameplay/inference-plan.json", "gameplay/result.json"):
        scale._pin(files, root / name, result["artifacts"][name])
    training = read_object(root / "resolved-config.json")
    published = read_object(root / "candidate.json")
    previous = read_object(root / "gameplay/resolved-config.json")
    protocol = read_object(root / "gameplay/inference-plan.json")
    if (result["status"] != "completed" or result["final_test_seeds_used"] != 0 or result["arm"] != arm
            or training["identity"] != round10_games._identity(training) or result["identity"] != training["identity"]
            or published["identity"] != training["identity"] or published["candidate"]["id"] != arm
            or previous["identity"] != round10_games._identity(previous) or arm not in previous["candidates"]
            or previous["training_identity"] != training["identity"] or previous["final_test_seeds_used"] != 0
            or previous["checkpoint_files"][arm] != published["candidate"]["checkpoint_files"]
            or read_object(root / "gameplay/result.json")["inference"] != protocol):
        raise ValueError(f"Unverified source checkpoint or gameplay protocol for {arm}")
    scale._validate_protocol(protocol, previous, protocol)
    return training, published["candidate"], previous, protocol


def _fresh_seeds(source, current, prep_dir, files):
    plan = load_plan(prep_dir)
    collection_path = current / "data/collection-plan.json"
    collection = read_object(collection_path)
    reserved = set().union(*plan["seeds"].values())
    reserved.update(range(collection["seed_start"], collection["seed_start"] + collection["seed_limit"]))
    reserved.update(collection["development_seeds"])
    for path in (source / "data/plan.json", collection_path, prep_dir / "plan.json", prep_dir / "plan-lock.json"):
        scale._pin(files, path)
    for kind in ("train", "dev"):
        table = ROOT / "data/stock_scale" / (kind + ".jsonl")
        scale._pin(files, table)
        reserved.update(r["episode_seed"] for r in read(table))
    for path in collection["blocked_board_files"]:
        reserved.update(r["episode_seed"] for r in read(Path(path)))
    final = plan["seeds"]["final_test"]
    if (len(set(SEEDS)) != 30 or set(SEEDS) & reserved or len(set(final)) != 500
            or identity(final) != collection["final_seed_list_sha256"]):
        raise ValueError("The fresh openings overlap a reserved pool or the final holdout changed")
    return dict(reserved_seeds_checked=len(reserved), final_seed_list_sha256=identity(final), final_test_pool_size=500)


def _inputs(source, current, out):
    files = {}
    left, right = (_source(root, arm, files) for root, arm in zip((source, current), ARMS, strict=True))
    t0, _, g0, p0 = left
    t1, _, g1, reference = right
    settings = g1["config"]
    if (Path(t1["baseline_run"]).resolve() != source or t1["baseline_identity"] != t0["identity"]
            or t0["config"] != t1["config"] or g0["config"] != settings or t0["training_recipe"] != t1["training_recipe"]
            or t1["training_recipe"]["kl_weight"] != 0 or t1["training_recipe"]["seed"] != 96730100
            or t0["initial_head_sha256"] != t1["initial_head_sha256"]
            or any(g0[k] != g1[k] for k in ("cap", "target_tile", "dtype", "temperature", "reference_environment"))
            or (g1["cap"], g1["target_tile"], g1["dtype"], g1["temperature"]) != (5000, 2048, "fp32", 1.)
            or any(p0[k] != reference[k] for k in ("mode", "selected_batch_size", "probe_sha256", "probe_indices", "encoder"))):
        raise ValueError("Both archived 4k heads must share the locked recipe, probes and single-board protocol")
    prep = Path(settings["preparation"])
    isolation = _fresh_seeds(source, current, prep, files)
    if any(g["final_seed_list_sha256"] != isolation["final_seed_list_sha256"] for g in (g0, g1)):
        raise ValueError("One of the archived arms uses a different final test split")
    snapshot, frozen = experiment.frozen_identity(Path(settings["base"]), Path(settings["official"]))
    frozen["checkpoint/head.pt"] = digest(Path(settings["official"]) / "head.pt")
    if frozen != t0["frozen_files"] or frozen != t1["frozen_files"]:
        raise ValueError("The frozen encoder or official head initialization changed")
    official = {name: frozen["checkpoint/" + name] for name in ("head.pt", *FILES)}
    checkpoints, predictions, hashes = {}, {}, {}
    for root, arm, (training, candidate, _, _) in zip((source, current), ARMS, (left, right), strict=True):
        ck, pred, sha, trial = round10_games._checkpoint(candidate, arm, root, training["identity"], official, files, out)
        if trial["hyperparameters"] != t0["training_recipe"] or trial["initial_head_sha256"] != t0["initial_head_sha256"]:
            raise ValueError("Checkpoint training recipe differs from its archived arm")
        checkpoints[arm], predictions[arm], hashes[arm] = ck, pred, sha

    dev_path = Path(t0["config"]["data"]) / "dev.jsonl"
    scale._pin(files, dev_path, t0["dev_file_sha256"])
    boards = read(dev_path)
    indices = reference["probe_indices"]
    if len(boards) != 2000 or len(indices) != 128 or identity([boards[i] for i in indices]) != reference["probe_sha256"]:
        raise ValueError("The archived single-board probe inputs changed")
    for module in ("round7_games.py", "staged_gameplay.py", "improve_gameplay.py", "gameplay.py",
                   "gameplay_episode.py", "gameplay_baseline.py", "gameplay_metrics.py", "game.py",
                   "preparation.py", "data.py", "experiment.py", "native.py"):
        path = Path(__file__).with_name(module).resolve()
        for previous in (g0, g1):
            scale._pin(files, path, previous["inputs_sha256"].get(str(path)))
    for module in (__file__, round10_games.__file__, round12_games.__file__):
        scale._pin(files, module)
    comparison = dict(schema_version=1, reference=ARMS[0], candidate=ARMS[1], seeds=SEEDS, initial=SEEDS[:SCREEN],
                      extension=SEEDS[SCREEN:], screening_rule=RULE, checkpoint_files=hashes,
                      source_runs=[str(source), str(current)], seed_audit=isolation,
                      fresh_games_if_stopped=20, fresh_games_if_extended=60, reused_games=0, final_test_seeds_used=0)
    improve.lock_json(out / "plan.json", comparison)
    scale._pin(files, out / "plan.json")
    resolved = dict(schema_version=1, config=settings, candidates=list(ARMS), checkpoints=checkpoints,
                    checkpoint_files=hashes, predictions=predictions, inputs_sha256=files, seeds=SEEDS,
                    screening_seeds=SEEDS[:SCREEN], cap=g1["cap"], target_tile=g1["target_tile"],
                    dtype=g1["dtype"], temperature=g1["temperature"], reference_environment=g1["reference_environment"],
                    final_seed_list_sha256=isolation["final_seed_list_sha256"], final_test_seeds_used=0)
    resolved["identity"] = identity(resolved)
    return resolved, snapshot, reference, boards


def _cohort(rows, seeds):
    wanted = set(seeds)
    return round12_games.cohort(*([r for r in rows[arm] if r["seed"] in wanted] for arm in ARMS), seeds)


def _screen(rows, resolved):
    metrics = _cohort(rows, SEEDS[:SCREEN])
    return dict(identity=resolved["identity"], cohort=metrics, rule=RULE, decision=screen_decision(metrics))


def _play(out, locked, snapshot, reference, boards):
    folder = out / "gameplay"
    prior = improve.read_json(folder / "result.json")
    published = improve.read_json(out / "result.json")
    sealed = improve.read_json(folder / "screen-10.json")
    protocol = improve.read_json(folder / "inference-plan.json")
    started = scale._started_seeds(folder, locked)
    if published and not prior or prior and (not sealed or not protocol):
        raise ValueError("Completed fresh comparison is missing sealed gameplay evidence")
    if protocol:
        scale._validate_protocol(protocol, locked, reference)
    elif sealed or any(started.values()):
        raise ValueError("Saved episodes require their original inference protocol")
    rows = gameplay.collect_results(folder, locked)
    if sealed and sealed != _screen(rows, locked):
        raise ValueError("The locked ten-opening decision differs from its replay")
    if not (sealed and sealed["decision"]["extend"]) and any(seeds.difference(SEEDS[:SCREEN]) for seeds in started.values()):
        raise ValueError("An extension seed was started without a positive sealed screening decision")
    events = gameplay.Events(folder)
    engine = None
    with ExitStack() as resources:
        for count in (SCREEN, len(SEEDS)):
            if count > SCREEN and not sealed["decision"]["extend"]:
                break
            required = set(SEEDS[:count])
            if any(required.difference(r["seed"] for r in rows[arm]) for arm in ARMS):
                if prior:
                    raise ValueError("Completed comparison is missing a required fresh episode")
                if engine is None:
                    from . import native
                    native.configure(SimpleNamespace(**locked["config"]))
                    budget = resources.enter_context(Budget(Path(locked["config"]["preparation"]),
                                                            "round13-fresh:" + locked["identity"][:12], 16 * 3600))
                    engine, protocol = scale._load_engine(folder, locked, reference, boards, events, budget.deadline)
                scale._play_stage(folder, locked, list(ARMS), rows, count, engine, events, budget.deadline)
                rows = gameplay.collect_results(folder, locked)
            if count == SCREEN and sealed is None:
                sealed = _screen(rows, locked)
                improve.lock_json(folder / "screen-10.json", sealed)
                events.emit("screening_completed", games=2 * SCREEN, extend=sealed["decision"]["extend"])
    size = len(SEEDS) if sealed["decision"]["extend"] else SCREEN
    if any([r["seed"] for r in rows[arm]] != SEEDS[:size] for arm in ARMS):
        raise ValueError("Completed paired openings differ from the prespecified screening rule")
    scale._verify_inputs(locked, snapshot)
    report = dict(status="completed", identity=locked["identity"], reference_id=ARMS[0], candidate_id=ARMS[1],
                  stage="paired_30" if size == 30 else "screened_out_10", inference=protocol, results=rows,
                  initial_10=sealed["cohort"], screen_decision=sealed["decision"], all_fresh=_cohort(rows, SEEDS[:size]),
                  games_per_arm=size, fresh_games=2 * size, reused_games=0, final_test_seeds_used=0,
                  episode_sha256={arm: {str(s): digest(folder / arm / str(s) / "result.json") for s in SEEDS[:size]}
                                  for arm in ARMS})
    if size > SCREEN:
        report["additional_20"] = _cohort(rows, SEEDS[SCREEN:])
    improve.lock_json(folder / "result.json", report)
    result = dict(status="completed", stage=report["stage"], identity=locked["identity"], games_per_arm=size,
                  fresh_games=2 * size, reused_games=0, final_test_seeds_used=0, decision=sealed["decision"],
                  files={name: digest(out / name) for name in ("plan.json", "gameplay/resolved-config.json",
                        "gameplay/inference-plan.json", "gameplay/screen-10.json", "gameplay/result.json")})
    improve.lock_json(out / "result.json", result)
    if not published:
        events.emit("completed", status="completed", games=2 * size, stage=report["stage"])
    return result


def run(source, current, out, *, plan_only=False):
    source, current, out = (Path(p).resolve() for p in (source, current, out))
    resources = read_object(current / "resolved-config.json")["config"]
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in
           (source, current, *(Path(resources[k]).resolve() for k in ("base", "checkpoint", "data", "preparation")))):
        raise ValueError("Fresh evaluation requires a separate output directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        folder = out / "gameplay"
        folder.mkdir(exist_ok=True)
        if (not (folder / "resolved-config.json").exists() and any(folder.iterdir())
                or not (out / "plan.json").exists() and any(folder.iterdir())):
            raise ValueError("Gameplay evidence exists without its original fresh-comparison plan")
        locked, snapshot, reference, boards = _inputs(source, current, out)
        improve.lock_json(folder / "resolved-config.json", locked)
        if plan_only:
            return dict(status="planned", seeds=SEEDS, rule=RULE, final_test_seeds_used=0)
        return _play(out, locked, snapshot, reference, boards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    result = run(args.baseline, args.candidate, args.out, plan_only=args.plan_only)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}))

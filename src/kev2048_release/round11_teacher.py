"""Extend the sealed ten-opening comparison to thirty with the same two heads."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, gameplay, improve, round7_games as scale, round8_retest, round10_games
from .data import digest, read
from .preparation import Budget, ROOT, RunLock, identity, load_plan
from .staged_gameplay import read_object


ARMS = round10_games.ARMS
OLD_SEEDS = list(round10_games.SEEDS)
NEW_SEEDS = list(range(2711239110, 2711239130))


def _cohort(rows, seeds):
    if any([r["seed"] for r in rows[arm]] != seeds for arm in ARMS):
        raise ValueError("Both heads must have one complete episode per paired opening")
    return dict(seeds=seeds, metrics={arm: scale._observations(rows[arm]) for arm in ARMS},
                paired=scale._paired(rows[ARMS[0]], rows[ARMS[1]]))


def _inputs(source, out):
    archive = round8_retest.check_archive(source)
    training = read_object(source / "resolved-config.json")
    old_dir = source / "gameplay"
    old = read_object(old_dir / "resolved-config.json")
    protocol = read_object(old_dir / "inference-plan.json")
    report = read_object(old_dir / "result.json")
    if (training["identity"] != archive["identity"] or old["training_identity"] != training["identity"]
            or old["identity"] != round10_games._identity(old) or report["identity"] != old["identity"]
            or report["inference"] != protocol or report["stage"] != "fixed_blind_10"
            or report["seeds"] != OLD_SEEDS or old["seeds"] != OLD_SEEDS or old["candidates"] != list(ARMS)
            or report["fresh_games"] != 20 or report["reference_games_reused"] != 0):
        raise ValueError("The source must be the completed paired ten-opening experiment")
    scale._validate_protocol(protocol, old, protocol)
    config = old["config"]
    mixed = Path(old["baseline"])
    if round8_retest.check_archive(mixed)["identity"] != old["baseline_training_identity"]:
        raise ValueError("The mixed control differs from the first ten games")
    plan = load_plan(Path(config["preparation"]))
    reserved = set().union(*plan["seeds"].values())
    historic = {r["episode_seed"] for split in ("train", "dev")
                for r in read(ROOT / "data" / "stock_scale" / (split + ".jsonl"))}
    final = plan["seeds"]["final_test"]
    if (len(set(final)) != 500 or old["final_seed_list_sha256"] != identity(final)
            or set(NEW_SEEDS) & (reserved | historic | set(OLD_SEEDS))
            or len(set(NEW_SEEDS)) != 20 or report["final_test_seeds_used"] != 0):
        raise ValueError("New development openings conflict with reserved or previously used seeds")

    settings = training["config"]
    boards = read(Path(settings["data"]) / "dev.jsonl")
    if (len(boards) != 2000
            or identity([boards[i] for i in protocol["probe_indices"]]) != protocol["probe_sha256"]):
        raise ValueError("The archived FP32 probe boards changed")
    snapshot, hashes = experiment.frozen_identity(Path(config["base"]), Path(config["official"]))
    hashes["checkpoint/head.pt"] = digest(Path(config["official"]) / "head.pt")
    if hashes != training["frozen_files"]:
        raise ValueError("The official encoder or head initialization changed")
    scale._verify_inputs(old, snapshot)
    old_rows = gameplay.collect_results(old_dir, old)
    if (old_rows != report["results"] or _cohort(old_rows, OLD_SEEDS)["metrics"] != report["metrics"]
            or any(digest(old_dir / arm / str(s) / "result.json") != report["episode_sha256"][arm][str(s)]
                   for arm in ARMS for s in OLD_SEEDS)):
        raise ValueError("The first ten paired results differ from the archived trajectories")

    comparison = dict(source=str(source), archived_gameplay_sha256=digest(old_dir / "result.json"),
                      models=old["checkpoints"], checkpoint_files=old["checkpoint_files"], initial_seeds=OLD_SEEDS,
                      additional_seeds=NEW_SEEDS, final_test_seed_list_sha256=identity(final),
                      primary="paired reach of 256 on previously unseen additional openings",
                      secondary=["paired score differences", "reach of 128 and 512"],
                      fresh_games=40, reused_games=20, final_test_seeds_used=0)
    improve.lock_json(out / "plan.json", comparison)
    files = dict(old["inputs_sha256"])
    for path in (out / "plan.json", source / "result.json", old_dir / "result.json",
                 old_dir / "resolved-config.json", old_dir / "inference-plan.json", Path(__file__)):
        scale._pin(files, path)
    resolved = dict(old, seeds=NEW_SEEDS, screening_seeds=NEW_SEEDS, inputs_sha256=files, fresh_games=40,
                    source_gameplay_identity=old["identity"], comparison_plan_sha256=digest(out / "plan.json"))
    resolved.pop("identity")
    resolved["identity"] = identity(resolved)
    return resolved, snapshot, protocol, boards, old_rows


def run(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("The extension requires a separate output directory")
    old_config = read_object(source / "gameplay" / "resolved-config.json")
    for ref in [old_config["baseline"], *old_config["checkpoints"].values(),
                *(old_config["config"][key] for key in ("base", "official", "preparation"))]:
        protected = Path(ref).resolve()
        if out.is_relative_to(protected) or protected.is_relative_to(out):
            raise ValueError("The extension output overlaps a source directory")
    out.mkdir(parents=True, exist_ok=True)
    game_dir = out / "gameplay"
    game_dir.mkdir(exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out):
        resolved, snapshot, reference, boards, old_rows = _inputs(source, out)
        lock = game_dir / "resolved-config.json"
        if not lock.is_file() and any(game_dir.iterdir()):
            raise ValueError("Existing game files lack a locked experiment identity")
        improve.lock_json(lock, resolved)
        events = gameplay.Events(game_dir)
        saved = improve.read_json(game_dir / "result.json")
        previous = improve.read_json(out / "result.json")
        started = scale._started_seeds(game_dir, resolved)
        protocol = improve.read_json(game_dir / "inference-plan.json")
        if protocol:
            scale._validate_protocol(protocol, resolved, reference)
        elif any(started.values()) or saved or previous:
            raise ValueError("Existing gameplay is missing the inference protocol")
        rows = gameplay.collect_results(game_dir, resolved)
        if any(len(records) < len(NEW_SEEDS) for records in rows.values()):
            if saved or previous:
                raise ValueError("Completed extension is missing one or more episodes")
            from . import native

            native.configure(SimpleNamespace(**resolved["config"]))
            budget_dir = Path(resolved["config"]["preparation"])
            with Budget(budget_dir, "round11-teacher:" + identity(str(out))[:12], 16 * 3600) as budget:
                engine, protocol = scale._load_engine(game_dir, resolved, reference, boards, events, budget.deadline)
                scale._play_stage(game_dir, resolved, list(ARMS), rows, len(NEW_SEEDS), engine, events, budget.deadline)
            rows = gameplay.collect_results(game_dir, resolved)
        scale._verify_inputs(resolved, snapshot)
        fresh = _cohort(rows, NEW_SEEDS)
        new_game_report = dict(status="completed", stage="additional_20", identity=resolved["identity"],
                               inference=protocol, results=rows, **fresh, fresh_games=40, final_test_seeds_used=0,
                               episode_sha256={arm: {str(s): digest(game_dir / arm / str(s) / "result.json")
                                                     for s in NEW_SEEDS} for arm in ARMS})
        improve.lock_json(game_dir / "result.json", new_game_report)
        combined = {arm: old_rows[arm] + rows[arm] for arm in ARMS}
        report = dict(status="completed", stage="paired_30", identity=resolved["identity"],
                      initial_10=_cohort(old_rows, OLD_SEEDS), additional_20=fresh,
                      all_30=_cohort(combined, OLD_SEEDS + NEW_SEEDS), fresh_games=40, reused_games=20,
                      total_games=60, final_test_seeds_used=0, candidate_id=ARMS[1], reference_id=ARMS[0],
                      initial_gameplay_sha256=digest(source / "gameplay" / "result.json"),
                      new_gameplay_sha256=digest(game_dir / "result.json"))
        improve.lock_json(out / "result.json", report)
        if not previous:
            events.emit("completed", status="completed", games=40, stage="paired_30", reused_games=20, total_games=60)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source, args.out)
    print(json.dumps({k: result[k] for k in ("status", "fresh_games", "reused_games", "total_games", "final_test_seeds_used")}))

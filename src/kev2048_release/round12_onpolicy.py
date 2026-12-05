"""Run the 4k teacher-labeled on-policy replacement comparison."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from . import experiment, improve, round8_retest, round12_corrections
from .data import digest, read
from .game import d4, flatten, legal
from .preparation import Budget, RunLock, identity, load_plan
from .prepared_data import stage_for
from .round6_order import artifacts
from .round7_scale import PATHS
from .staged_gameplay import read_object
from .teacher import labels


ARM = "onpolicy-4000-kl0"
CONTROL = "teacher-4000-kl0"
SEEDS = list(range(2711239100, 2711239130))
RAW_FLOORS = dict(early=9186.25, middle=31651.5)
QUOTAS = {f"{stage}/{kind}": 250 for stage in RAW_FLOORS for kind in ("high", "ordinary")}


def protocol(source, reference, out):
    prior = round8_retest.check_archive(source)
    control = read_object(source / "resolved-config.json")
    benchmark = read_object(reference / "result.json")
    proof = read_object(reference / "verification.json")
    config = control["config"]
    original = experiment.completed_trial(source / "training", control["identity"])
    final = load_plan(Path(config["preparation"]))["seeds"]["final_test"]
    if (prior["arm"] != CONTROL or prior["training"] != original or not original
            or original["arm"] != CONTROL or original["train_rows"] != 4000
            or original["training_seed"] != 96730100 or original["hyperparameters"]["kl_weight"] != 0
            or original["hyperparameters"] != control["training_recipe"]):
        raise ValueError("Expected the original teacher-only 4k KL-zero training result")
    if (benchmark["status"] != "completed" or benchmark["total_games"] != 60
            or benchmark["all_30"]["seeds"] != SEEDS or benchmark["candidate_id"] != CONTROL
            or benchmark["final_test_seeds_used"] != 0 or proof["formal_replay"]["episodes"] != 60
            or proof["evidence_sha256"]["result.json"] != digest(reference / "result.json")
            or benchmark["initial_gameplay_sha256"] != digest(source / "gameplay/result.json")
            or benchmark["new_gameplay_sha256"] != digest(reference / "gameplay/result.json")
            or len(set(final)) != 500 or set(final) & set(SEEDS)):
        raise ValueError("The fixed 30-game baseline or its held-out test group changed")
    panel = round12_corrections.select(out, source, reference)
    plan = dict(schema_version=1, arm=ARM, control=CONTROL, baseline_run=str(source),
                reference_gameplay_run=str(reference), baseline_identity=control["identity"],
                previous_training_sha256=digest(source / "training/result.json"),
                previous_gameplay_sha256=digest(reference / "result.json"), training_recipe=control["training_recipe"],
                retained_teacher_rows=3000, replacement_rows=1000, replacement_buckets=QUOTAS,
                relative_cost_floor=.5, raw_regret_cutoffs=RAW_FLOORS, threshold_both_required=True,
                training_seed_start=2811230000, training_seed_pool_size=1000,
                stages=dict(early=1200, middle=1200, late=1600), fixed_early_stop_rows=2000,
                fixed_teacher_panel_rows=1000, matched_panel_sha256=panel["boards_sha256"],
                matched_dev_rows=panel["rows"], game_seeds=SEEDS, reuse_control_games=30,
                endpoints=["paired threshold crossings and score", "64 to 128 and 128 to 256 conversions",
                           "paired error costs on the original model's crowded 128 and early boards",
                           "error costs on the candidate's own development trajectories"],
                final_test_seed_list_sha256=identity(final), final_test_seeds_used=0)
    plan["identity"] = identity(plan)
    improve.lock_json(out / "plan.json", plan)
    return plan, control


def check_data(out, plan, control):
    folder = out / "data"
    report = read_object(folder / "manifest.json")
    source, reference = Path(plan["baseline_run"]), Path(plan["reference_gameplay_run"])
    if (report["status"] != "completed" or report["final_test_seeds_used"] != 0
            or report["identity"] != identity({k: v for k, v in report.items() if k != "identity"})
            or report["final_test_seed_list_sha256"] != plan["final_test_seed_list_sha256"]
            or any(digest(folder / name) != sha for name, sha in report["files"].items())):
        raise ValueError("The collected training data or its manifest changed")
    original, mixed, additions = (read(path) for path in
                                  (source / "data/train.jsonl", folder / "train.jsonl", folder / "new-boards.jsonl"))
    changed = [i for i, (a, b) in enumerate(zip(original, mixed, strict=True)) if a != b]
    if (len(mixed) != 4000 or len(changed) != 1000 or len(additions) != 1000
            or changed != sorted(report["replaced_indices"])
            or any(a["stage"] != b["stage"] for a, b in zip(original, mixed, strict=True))
            or Counter(r["stage"] for r in mixed) != plan["stages"]
            or Counter(r["source_policy"] for r in mixed) != {"teacher": 3000, "current-kev": 1000}
            or {identity(mixed[i]) for i in changed} != {identity(r) for r in additions}):
        raise ValueError("The replacement must preserve 3000 original row positions and every training stage")
    blocked = set()
    context = read_object(folder / "collection-plan.json")
    if (context["development_seeds"] != SEEDS or context["seed_start"] != plan["training_seed_start"]
            or context["per_bucket"] != 250 or context["raw_regret_cutoffs"] != RAW_FLOORS
            or context["checkpoint_files"] != read_object(source / "training/result.json")["checkpoint_files"]):
        raise ValueError("Training positions were collected with another model, split or cost definition")
    config = control["config"]
    board_files = {Path(p) for p in context["blocked_board_files"]}
    required = {source / "data/train.jsonl", source / "data/panel.jsonl",
                Path(config["data"]) / "train.jsonl", Path(config["data"]) / "dev.jsonl",
                Path(control["source_run"]) / "data/train-8000.jsonl"}
    if not required.issubset(board_files):
        raise ValueError("Training collection does not isolate the archived datasets")
    for p in board_files:
        blocked.update(d4(flatten(r["board"])) for r in read(p))
    for path in (source, reference):
        games = read_object(path / "gameplay/result.json")
        for arm, episodes in games["results"].items():
            for episode in episodes:
                moves = path / "gameplay" / arm / str(episode["seed"]) / "moves.jsonl"
                if digest(moves) != episode["moves_sha256"]:
                    raise ValueError("Development trajectory changes would affect board isolation")
                for move in read(moves):
                    blocked.update((d4(flatten(move["before"])), d4(flatten(move["after"]))))
    seen, buckets, plies = set(), Counter(), defaultdict(list)
    per_stage = Counter()
    seed_end = context["seed_start"] + report["prefix_games"]
    for row in additions:
        state = flatten(row["board"])
        canonical = d4(state)
        values = row["action_values"]
        best, ties, _ = labels(values)
        source_action = row["source_action"]
        if (row["split"] != "train" or row["source_policy"] != "current-kev" or row["teacher_identity"]["depth"] != 3
                or row["stage"] != stage_for(state) or legal(state) != row["valid_moves"]
                or set(values) != set(legal(state)) or best != row["action"] or ties != row["best_actions"]
                or source_action not in values or row["source_best_hit"] != (source_action in ties)
                or not context["seed_start"] <= row["episode_seed"] < seed_end
                or canonical in seen or canonical in blocked):
            raise ValueError("A new training row fails its teacher, provenance or D4 isolation check")
        seen.add(canonical)
        maximum, minimum = max(values.values()), min(values.values())
        gap = maximum - values[source_action]
        cost = gap / (maximum - minimum) if maximum != minimum and source_action not in ties else 0.
        high = cost >= .5 and gap >= RAW_FLOORS[row["stage"]]
        buckets[row["stage"] + ("/high" if high else "/ordinary")] += 1
        plies[row["episode_seed"]].append(row["ply"])
        per_stage[row["episode_seed"], row["stage"]] += 1
    matched = {d4(flatten(r["board"])) for r in read(out / "matched-corrections/boards.jsonl")}
    if (buckets != QUOTAS or buckets != report["selected_buckets"] or seen & matched
            or max(per_stage.values()) > context["max_per_stage_per_game"]
            or len({d4(flatten(row["board"])) for row in mixed}) != 4000
            or any(b-a < context["min_ply_spacing"] for turns in plies.values()
                   for a, b in zip(sorted(turns), sorted(turns)[1:]))):
        raise ValueError("Replacement quotas, row uniqueness, spacing or matched panel isolation failed")
    audit = dict(rows=4000, literally_unchanged=3000, new_rows=1000, selected_buckets=dict(buckets),
                 new_training_seed_count=len(plies), collected_games=report["prefix_games"],
                 disjoint_from_historical_and_development=True, matched_panel_d4_overlap=0,
                 stages_at_all_indices_equal=True, protected_board_classes=len(blocked))
    improve.lock_json(out / "data-check.json", audit)
    return report


def run(source, reference, out, *, plan_only=False):
    source, reference, out = (Path(p).resolve() for p in (source, reference, out))
    config = read_object(source / "resolved-config.json")["config"]
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in
           [source, reference, *(Path(config[k]).resolve() for k in PATHS)]):
        raise ValueError("Use a separate output directory for the on-policy comparison")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out):
        plan, control = protocol(source, reference, out)
        if plan_only:
            return dict(status="planned", matched_dev_rows=plan["matched_dev_rows"], final_test_seeds_used=0)
        if not (out / "data/manifest.json").exists():
            subprocess.run([sys.executable, "-B", "-u", "-m", "kev2048_release.round12_data", "--out",
                            str(out / "data"), "--round10", str(source), "--round11", str(reference)], check=True)
        from . import native, round12_data, round12_fit, round12_games, round12_diagnosis

        previous = improve.read_json(out / "result.json")
        if previous and previous["artifacts"] != artifacts(out):
            raise ValueError("The published on-policy experiment evidence changed")
        data = check_data(out, plan, control)
        snapshot, frozen = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
        frozen["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
        if frozen != control["frozen_files"]:
            raise ValueError("The frozen official model or initial head changed")
        resolved = dict(schema_version=1, arm=ARM, config=config, baseline_run=str(source),
                        baseline_identity=control["identity"], reference_gameplay_run=str(reference), game_seeds=SEEDS,
                        train_rows=4000, dev_rows=2000, panel_rows=1000, training_recipe=plan["training_recipe"],
                        initial_head_sha256=control["initial_head_sha256"], frozen_files=frozen,
                        plan_identity=plan["identity"], data_manifest_sha256=digest(out / "data/manifest.json"),
                        data_files={"train.jsonl": data["files"]["train.jsonl"]},
                        dev_file_sha256=control["dev_file_sha256"], panel_file_sha256=control["data_files"]["panel.jsonl"],
                        matched_panel_sha256=plan["matched_panel_sha256"], raw_regret_cutoffs=RAW_FLOORS,
                        final_test_seeds_used=0, implementation_sha256={
                            Path(m).name: digest(Path(m)) for m in (__file__, round12_fit.__file__, round12_data.__file__,
                            round12_games.__file__, round12_diagnosis.__file__, round12_corrections.__file__)})
        resolved["identity"] = identity(resolved)
        improve.lock_json(out / "resolved-config.json", resolved)
        if not previous:
            native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
        events = experiment.Events(out)
        budget_scope = (nullcontext(SimpleNamespace(deadline=float("inf"))) if previous else
                        Budget(Path(config["preparation"]), "round12-fit-and-evaluate:" + identity(str(out))[:12], 16 * 3600))
        with budget_scope as budget:
            training = round12_fit.train(out, resolved, events, budget.deadline)
            candidate = round12_fit.candidate_for(out, training)
            improve.lock_json(out / "candidate.json", dict(identity=resolved["identity"], candidate=candidate,
                                                          final_test_seeds_used=0))
            panel = round12_fit.evaluate_panel(out, resolved, events, budget.deadline)
            if panel["baseline"] != read_object(source / "panel/result.json")["pure_teacher"]:
                raise ValueError("The teacher-only reference no longer reproduces its 1000-board evaluation")
            matched = round12_corrections.evaluate(out, resolved, budget.deadline)
            gc.collect()
            games = round12_games.run(out, resolved, candidate, budget.deadline)
            if (games.get("status") != "completed" or games["candidate_id"] != ARM or games["reference_id"] != CONTROL
                    or games["fresh_games"] != len(SEEDS) or games["reference_games_reused"] != len(SEEDS)
                    or any([episode["seed"] for episode in games["results"][arm]] != SEEDS for arm in (CONTROL, ARM))):
                raise ValueError("The candidate did not complete the fixed development openings")
            diagnosis = round12_diagnosis.diagnose(out, resolved)
            for arm, key in ((ARM, "candidate_steps_scored"), (CONTROL, "reference_steps_reused")):
                if diagnosis[key] != sum(episode["turn"] for episode in games["results"][arm]):
                    raise ValueError("Every move in both development arms must have a teacher diagnosis")
            if (training["arm"] != ARM or panel["rows"] != 1000 or panel["status"] != "completed"
                    or matched["status"] != "completed" or diagnosis.get("status") != "completed"
                    or any(section["final_test_seeds_used"] != 0 for section in (training, panel, matched, games, diagnosis))):
                raise ValueError("The on-policy comparison has incomplete evidence")
            from .feature_cache import frozen_inputs
            if frozen_inputs(Path(config["base"]), Path(config["checkpoint"])) != snapshot:
                raise ValueError("Frozen inputs changed during evaluation")
            result = dict(status="completed", identity=resolved["identity"], arm=ARM, baseline_arm=CONTROL,
                          training=training, data="data/manifest.json", panel="panel/result.json",
                          matched="matched-corrections/result.json", gameplay="gameplay/result.json",
                          diagnosis="diagnosis/result.json", fresh_games=games["fresh_games"],
                          reused_games=games["reference_games_reused"], final_test_seeds_used=0, artifacts=artifacts(out))
            improve.lock_json(out / "result.json", result)
            if not previous:
                events.emit("completed", status="completed", fresh_games=30, reused_games=30)
            return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--plan-only", action="store_true")
    args = cli.parse_args()
    report = run(args.baseline, args.reference, args.out, plan_only=args.plan_only)
    print(json.dumps({k: report[k] for k in ("status", "matched_dev_rows", "fresh_games", "reused_games",
                                            "final_test_seeds_used") if k in report}))

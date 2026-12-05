"""Audit repeated and persistent high-cost actions on a locked rollout panel."""

import argparse
from collections import Counter
from itertools import pairwise
import json
import math
from pathlib import Path

from .data import digest, read
from .game import d4, flatten, legal
from .improve import lock_json
from .preparation import RunLock, identity, load_plan
from .prepared_data import _atomic_jsonl, stage_for
from .staged_gameplay import read_object
from .teacher import Teacher, labels


EPOCHS = tuple(range(21, 31))
CUTOFFS = {"early": 9186.25, "middle": 31651.5}
MAX_TILES = (64, 128)
GROUPS = ("recurrent_harmful", "persistent_severe", "other")
TOP = 5


def _pin(files, path, expected=None):
    path = Path(path).resolve()
    sha = digest(path)
    if (expected is not None and sha != expected) or files.get(str(path), sha) != sha:
        raise ValueError(f"Round 17 input changed: {path}")
    files[str(path)] = sha
    return path


def _object(files, path, expected=None):
    return read_object(_pin(files, path, expected))


def _snapshot(path, files):
    snapshot = _object(files, path)
    for name, expected in snapshot.items():
        actual = Path(name)
        if actual.stat().st_mtime_ns != expected["mtime_ns"] or digest(actual) != expected["sha256"]:
            raise ValueError(f"Protected source changed: {actual}")
    return len(snapshot)


def _inputs(out):
    files = {}
    plan = _object(files, out / "plan.json")
    protected = _snapshot(out / "source-snapshot.json", files)
    old = Path(plan["source_run"]).resolve()
    if old.is_relative_to(out) or out.is_relative_to(old):
        raise ValueError("Round 17 output must be separate from the source run")
    result = _object(files, old / "result.json")
    old_plan = _object(files, old / "plan.json", result["files"]["plan.json"])
    if (result["identity"] != plan["source_identity"] or result["status"] != "completed"
            or result["fresh_games"] or result["final_test_seeds_used"]
            or plan["fresh_games"] or plan["final_test_seeds_used"]
            or tuple(plan["epochs"]) != EPOCHS or plan["teacher_audit"]["depths"] != [3, 5]):
        raise ValueError("Expected the sealed Round 16 four-arm result and fixed diagnostic plan")
    source = Path(old_plan["source_run"]).resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("Round 17 output overlaps the panel source")
    resolved = _object(files, source / "resolved-config.json")
    manifest = _object(files, source / "data/manifest.json")
    if (resolved["identity"] != old_plan["source_identity"] or resolved["data_identity"] != manifest["identity"]
            or manifest["final_test_seeds_used"]):
        raise ValueError("Original fixed board manifest differs from the source run")
    panel = read(_pin(files, source / "data/panel.jsonl", manifest["files"]["panel.jsonl"]))
    if (len(panel) != plan["panel_rows"] or len({d4(flatten(r["board"])) for r in panel}) != len(panel)
            or Counter(r["max_tile"] for r in panel) != {64: 128, 128: 128}):
        raise ValueError("The diagnostic requires the original balanced 256-board panel")
    prep = Path(resolved["config"]["preparation"])
    old_preparation = load_plan(prep)
    reserved = old_preparation["seeds"]["final_test"]
    if (len(set(reserved)) != plan["final_test_pool_size"] or identity(reserved) != plan["final_test_seed_list_sha256"]
            or any(row["episode_seed"] in reserved for row in panel)):
        raise ValueError("The reserved final seed list or partition differs")
    teacher_dir = Path(old_preparation["teacher_dir"])
    teacher_manifest = _object(files, teacher_dir / "manifest.json", old_preparation["teacher_manifest_sha256"])
    _pin(files, teacher_dir / "teacher.dll", teacher_manifest["dll_sha256"])
    for path in (prep / "plan.json", prep / "plan-lock.json", Path(__file__),
                 Path(__file__).with_name("teacher.py"), Path(__file__).with_name("game.py")):
        _pin(files, path)
    arms = [f"{arm}-{seed}" for seed in plan["seeds"] for arm in ("constant", "decay")]
    if len(arms) != 4 or set(result["trials"]) != set(arms):
        raise ValueError("Source lacks the four paired trials")
    predictions = {}
    for arm in arms:
        name = f"{arm}/result.json"
        trial = _object(files, old / name, result["files"][name])
        if trial != result["trials"][arm] or trial["final_test_seeds_used"] or trial["completed_epochs"] != 30:
            raise ValueError(f"Archived trial differs from the paired result: {arm}")
        raw = _object(files, old / arm / "panel-predictions.json", trial["artifacts"]["panel-predictions.json"])
        predictions[arm] = {epoch: raw[str(epoch)] for epoch in EPOCHS}
        if any(len(rows) != len(panel) for rows in predictions[arm].values()):
            raise ValueError(f"Archived trial predictions do not cover the fixed panel: {arm}")
    return plan, panel, predictions, teacher_dir, files, protected


def _teacher_labels(target, panel, teacher_dir, run_id):
    path = target / "teacher-labels.json"
    if path.exists():
        evidence = read_object(path)
        unsigned = {key: val for key, val in evidence.items() if key != "audit_identity"}
        if evidence["run_identity"] != run_id or evidence["audit_identity"] != identity(unsigned):
            raise ValueError("Existing Round 17 teacher-label cache differs")
        return evidence
    depth3, depth5 = (Teacher(teacher_dir, depth) for depth in (3, 5))
    audit = []
    for index, row in enumerate(panel):
        board = flatten(row["board"])
        if (row["max_tile"] != max(board) or row["valid_moves"] != legal(board)
                or row["stage"] != stage_for(board) or row["stage"] not in CUTOFFS
                or row["empty_count"] != board.count(0)):
            raise ValueError(f"The panel board metadata differs at index {index}")
        pair = {}
        for depth, teacher in ((3, depth3), (5, depth5)):
            values = teacher.values(board)
            action, best, epsilon = labels(values)
            if list(values) != row["valid_moves"]:
                raise ValueError(f"Teacher returned unexpected legal moves at index {index}")
            pair[f"depth{depth}"] = dict(action_values=values, action=action, best_actions=best, tie_epsilon=epsilon)
        if (pair["depth3"] != {k: row[k] for k in pair["depth3"]}
                or row["teacher_identity"]["depth"] != 3
                or row["teacher_identity"]["teacher_dll_sha256"] != depth3.manifest["dll_sha256"]):
            raise ValueError(f"Depth 3 did not exactly reproduce the original label at index {index}")
        best3, best5 = (set(pair[key]["best_actions"]) for key in ("depth3", "depth5"))
        audit.append(dict(index=index, **pair, stable_best_set=best3 == best5,
                          disjoint_best_sets=not bool(best3 & best5)))
    evidence = dict(run_identity=run_id, rows=audit, teacher_dll_sha256=depth3.manifest["dll_sha256"],
                    depth3_exact_rows=len(audit), teacher_audit_only=True)
    evidence["audit_identity"] = identity(evidence)
    lock_json(path, evidence)
    return evidence


def _choice(row, record, epoch):
    moves, values = row["valid_moves"], row["action_values"]
    if set(moves) != set(values) or len(set(moves)) < 2 or len(moves) != len(set(moves)):
        raise ValueError("A panel row must have values for at least two distinct legal moves")
    probs = record["probabilities"]
    if (len(probs) != len(moves) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in probs)
            or not math.isclose(math.fsum(probs), 1., rel_tol=0, abs_tol=1e-5)):
        raise ValueError("Invalid legal move probability vector")
    order = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)
    action = moves[order[0]]
    hit = action in row["best_actions"]
    if action != record["predicted"] or (record.get("best_hit", hit) != hit):
        raise ValueError("Archived action or best-hit differs from its recorded probabilities")
    gap = max(values.values()) - values[action]
    span = max(values.values()) - min(values.values())
    cost = gap / span if span and not hit else 0.
    return dict(epoch=epoch, action=action, probabilities=probs, runner_up=moves[order[1]],
                margin=probs[order[0]] - probs[order[1]], hit=hit, raw_gap=gap,
                cost=cost, strict=cost >= .5 and gap >= CUTOFFS[row["stage"]])


def _transition(before, after):
    delta = after["cost"] - before["cost"]
    return dict(before=before["epoch"], after=after["epoch"], from_action=before["action"],
                to_action=after["action"], flip=before["action"] != after["action"], cost_delta=delta,
                cost_increased=delta > 0, cost_decreased=delta < 0,
                lost_teacher_hit=before["hit"] and not after["hit"],
                recovered_teacher_hit=not before["hit"] and after["hit"],
                introduced_strict=not before["strict"] and after["strict"],
                repaired_strict=before["strict"] and not after["strict"])


def _classification(flips, severe_epochs):
    recurrent = flips >= 3 and severe_epochs >= 1
    persistent = severe_epochs >= 8
    return dict(recurrent_harmful=recurrent, persistent_severe=persistent, both=recurrent and persistent,
                other=not recurrent and not persistent)


def board_diagnosis(row, records, label_audit, index, arm):
    decisions = [_choice(row, records[epoch], epoch) for epoch in EPOCHS]
    transitions = [_transition(a, b) for a, b in pairwise(decisions)]
    flips, severe = sum(t["flip"] for t in transitions), sum(d["strict"] for d in decisions)
    return dict(
        arm=arm, index=index, board=row["board"], max_tile=row["max_tile"], empty_count=row["empty_count"],
        source_arm=row["source_arm"], episode_seed=row["episode_seed"], ply=row["ply"], trace_path=row["trace_path"],
        valid_moves=row["valid_moves"], teacher_labels={k: label_audit[k] for k in ("depth3", "depth5", "stable_best_set",
                                                                                    "disjoint_best_sets")},
        decisions=decisions, transitions=transitions, classification=_classification(flips, severe),
        flips=flips, severe_epochs=severe, cost_increase_sum=math.fsum(max(0., t["cost_delta"]) for t in transitions),
        cost_decrease_sum=math.fsum(max(0., -t["cost_delta"]) for t in transitions),
        net_cost_change=decisions[-1]["cost"] - decisions[0]["cost"])


def _transition_summary(transitions):
    flags = ("flip", "cost_increased", "cost_decreased", "lost_teacher_hit", "recovered_teacher_hit",
             "introduced_strict", "repaired_strict")
    deltas = [t["cost_delta"] for t in transitions]
    directions = Counter(f'{t["from_action"]}->{t["to_action"]}' for t in transitions if t["flip"])
    return dict(records=len(transitions), counts={k: sum(t[k] for t in transitions) for k in flags},
                cost_increase_sum=math.fsum(max(d, 0.) for d in deltas),
                cost_decrease_sum=math.fsum(max(-d, 0.) for d in deltas),
                net_cost_change=math.fsum(deltas), flip_directions=dict(sorted(directions.items())))


def _example(row, **extra):
    fields = ("index", "board", "episode_seed", "ply", "source_arm", "trace_path", "teacher_labels", "flips",
              "severe_epochs", "net_cost_change", "cost_increase_sum", "cost_decrease_sum", "classification")
    return dict(**{k: row[k] for k in fields}, actions=[d["action"] for d in row["decisions"]], **extra)


def _contributors(rows, value, include, name):
    ordered = sorted((row for row in rows if include(row)), key=lambda r: (-value(r), r["index"]))
    return [_example(row, **{name: value(row)}) for row in ordered[:TOP]]


def _summarize(rows):
    groups = {}
    for group in (*GROUPS, "both", "all"):
        selected = rows if group == "all" else [r for r in rows if r["classification"][group]]
        stable = sum(r["teacher_labels"]["stable_best_set"] for r in selected)
        groups[group] = dict(rows=len(selected), stable_best_sets=stable,
                             stable_best_set_rate=stable / len(selected) if selected else None,
                             disjoint_best_sets=sum(r["teacher_labels"]["disjoint_best_sets"] for r in selected),
                             episode_count=len({(r["source_arm"], r["episode_seed"]) for r in selected}))
    by_epoch = []
    for index, epoch in enumerate(EPOCHS):
        choices = [r["decisions"][index] for r in rows]
        by_epoch.append(dict(epoch=epoch, hits=sum(d["hit"] for d in choices), strict=sum(d["strict"] for d in choices),
                             mean_cost=math.fsum(d["cost"] for d in choices) / len(choices),
                             action_counts=dict(Counter(d["action"] for d in choices))))
    transitions = []
    for index, (left, right) in enumerate(pairwise(EPOCHS)):
        moves = [r["transitions"][index] for r in rows]
        worst = max(rows, key=lambda r: (r["transitions"][index]["cost_delta"], -r["index"]))
        best = min(rows, key=lambda r: (r["transitions"][index]["cost_delta"], r["index"]))
        up, down = (r["transitions"][index]["cost_delta"] for r in (worst, best))
        transitions.append(dict(
            before=left, after=right, **_transition_summary(moves),
            largest_increase=_example(worst, cost_delta=up) if up > 0 else None,
            largest_decrease=_example(best, cost_delta=down) if down < 0 else None))
    return dict(groups=groups, by_epoch=by_epoch, transitions=transitions,
                total_transitions=_transition_summary([t for r in rows for t in r["transitions"]]),
                top_cost_increases=_contributors(rows, lambda r: r["cost_increase_sum"],
                                                lambda r: r["cost_increase_sum"] > 0, "contribution"),
                top_cost_repairs=_contributors(rows, lambda r: r["cost_decrease_sum"],
                                              lambda r: r["cost_decrease_sum"] > 0, "contribution"),
                top_net_harm=_contributors(rows, lambda r: r["net_cost_change"],
                                           lambda r: r["net_cost_change"] > 0, "contribution"))


def _completed(target, binding):
    output = target / "result.json"
    if not output.exists():
        return None
    report = read_object(output)
    unsigned = {k: v for k, v in report.items() if k != "result_identity"}
    if (report["binding"] != binding or report["status"] != "completed"
            or report["result_identity"] != identity(unsigned)
            or set(report["files"]) != {"teacher-labels.json", "boards.jsonl"}):
        raise ValueError("Completed Round 17 diagnosis differs from its bound inputs")
    for name, sha in report["files"].items():
        _pin({}, target / name, sha)
    return report


def run(out):
    out = Path(out).resolve()
    plan, panel, predictions, teacher_dir, inputs, protected = _inputs(out)
    target = out / "diagnosis"
    target.mkdir(exist_ok=True)
    binding = dict(inputs_sha256=inputs, epochs=list(EPOCHS), protected_files=protected,
                   source_identity=plan["source_identity"], max_tiles=list(MAX_TILES),
                   final_test_seed_list_sha256=plan["final_test_seed_list_sha256"])
    binding["identity"] = identity(binding)
    with RunLock(target):
        if existing := _completed(target, binding):
            return existing
        audit = _teacher_labels(target, panel, teacher_dir, binding["identity"])
        if (len(audit["rows"]) != len(panel) or audit["depth3_exact_rows"] != len(panel)
                or [a["index"] for a in audit["rows"]] != list(range(len(panel)))):
            raise ValueError("Teacher label audit does not cover every panel row")
        evidence, arms = [], {}
        for arm, by_epoch in predictions.items():
            rows = [board_diagnosis(row, {e: predictions[i] for e, predictions in by_epoch.items()}, label_audit, i, arm)
                    for i, (row, label_audit) in enumerate(zip(panel, audit["rows"], strict=True))]
            evidence.extend(rows)
            arms[arm] = {str(tile): _summarize([row for row in rows if row["max_tile"] == tile])
                         for tile in MAX_TILES}
        output = target / "boards.jsonl"
        if output.exists():
            if read(output) != evidence:
                raise ValueError("Partially completed Round 17 board audit differs on resume")
        else:
            _atomic_jsonl(output, evidence)
        report = dict(status="completed", binding=binding, arms=arms, panel_rows=len(panel), arm_board_rows=len(evidence),
                      depth3_exact_rows=audit["depth3_exact_rows"], fresh_games=0, final_test_seeds_used=0,
                      cohort_note="Recurrent and persistent can overlap. Other is their union's complement.",
                      label_note="Depth 3 scores determine all diagnostic costs. Depth 5 only measures label sensitivity.",
                      cost_note="Cost decrease sums are nonnegative magnitudes. Net is increase minus decrease.",
                      files={name: digest(target / name) for name in ("teacher-labels.json", "boards.jsonl")})
        report["result_identity"] = identity(report)
        lock_json(target / "result.json", report)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps({k: result[k] for k in ("status", "result_identity", "arm_board_rows", "depth3_exact_rows",
                                            "fresh_games", "final_test_seeds_used")}), flush=True)

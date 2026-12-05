"""Score each saved gameplay move with the qualified CPU teacher."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from . import preparation as prep
from .data import digest, read
from .game import d4, flatten, legal
from .gameplay_episode import _chosen_action, _policy_probabilities
from .improve import lock_json
from .prepared_data import STAGES, _atomic_jsonl, label_values, stage_for
from .teacher import Teacher


ARMS = ("scale-4000-kl0", "teacher-4000-kl0")
OLD_SEEDS = tuple(range(2711239100, 2711239110))
NEW_SEEDS = tuple(range(2711239110, 2711239130))
BUCKETS = ("all", *STAGES, "tile128")
HIGH_COST = .5
TIE_FRACTION = .01
TAIL_TURNS = 10


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pin(path, evidence, *expected):
    sha = digest(path)
    if any(sha != value for value in expected):
        raise ValueError(f"Archived diagnostic source changed: {path}")
    evidence[str(path)] = sha
    return path


def _resolve_gameplay(root, expected_seeds, evidence, old_artifacts=None):
    root = root / "gameplay"
    paths = [root / name for name in ("resolved-config.json", "result.json")]
    if old_artifacts is None:
        resolved, result = [_json(_pin(p, evidence)) for p in paths]
    else:
        resolved, result = [_json(_pin(p, evidence, old_artifacts[f"gameplay/{p.name}"])) for p in paths]
    run_identity = prep.identity({k: v for k, v in resolved.items() if k != "identity"})
    if (resolved["identity"] != run_identity or result["identity"] != run_identity
            or result["status"] != "completed" or resolved["final_test_seeds_used"] != 0
            or result["final_test_seeds_used"] != 0 or set(resolved["checkpoint_files"]) != set(ARMS)
            or not set(expected_seeds).issubset(resolved["seeds"])):
        raise ValueError(f"Expected completed sealed development gameplay at {root}")
    return root, resolved, result


def _read_sequence(source, arm, seed, evidence, old_artifacts=None):
    folder, resolved, report = source
    path = folder / arm / str(seed)
    expected = dict(arm=arm, split="gameplay_dev", run_identity=resolved["identity"], seed=seed,
                    checkpoint_head_sha256=resolved["checkpoint_files"][arm]["head.pt"],
                    device="cuda", dtype="fp32", temperature=1.0, cap=resolved["cap"])
    for name in ("identity.json", "result.json", "moves.jsonl"):
        sha = (old_artifacts[f"gameplay/{arm}/{seed}/{name}"],) if old_artifacts else ()
        _pin(path / name, evidence, *sha)
    if "episode_sha256" in report:
        _pin(path / "result.json", evidence, report["episode_sha256"][arm][str(seed)])
    meta = _json(path / "identity.json")
    if (meta["schema_version"] != 1 or meta["seed"] != seed or meta["cap"] != expected["cap"]
            or meta["metadata"] != {k: v for k, v in expected.items() if k not in ("seed", "cap")}):
        raise ValueError(f"Saved gameplay identity differs: {path}")
    result, moves = prep.verify_episode(path, expected)
    matched = [row for row in report["results"][arm] if row["seed"] == seed]
    if matched != [result]:
        raise ValueError(f"The completed gameplay report differs from its trajectory: {path}")
    for row in moves:
        options = row["legal_moves"]
        if (row["action_values"] is not None
                or row["action"] != _chosen_action(options, _policy_probabilities(options, row["probabilities"]))):
            raise ValueError(f"Saved action does not match policy argmax: {path}, turn {row['turn']}")
    return result, moves


def _judgment(options, action, values):
    if list(values) != options or action not in options or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Teacher scores must match the replayed legal actions in order")
    best, ties, _ = (label_values(values, TIE_FRACTION) if len(options) >= 2
                     else (action, [action], 0.0))
    hit = action in ties
    raw_gap = values[best] - values[action]
    span = values[best] - min(values.values())
    cost = raw_gap / span if span and not hit else 0.0
    return dict(action=action, teacher_action=best, best_actions=ties, teacher_values=values, hit=hit,
                raw_gap=raw_gap, normalized_cost=cost, high_cost=cost >= HIGH_COST,
                legal_actions=len(options), all_equal=span == 0, choice=len(options) >= 2)


def _step(arm, seed, move, values):
    board = flatten(move["before"])
    return dict(arm=arm, seed=seed, turn=move["turn"], stage=stage_for(board), max_tile=max(board),
                reached_tile=move["max_tile"], empty_cells=board.count(0),
                **_judgment(move["legal_moves"], move["action"], values))


def _optional_mean(values):
    return mean(values) if values else None


def _tally(records):
    choices = [row for row in records if row["choice"]]
    n = len(choices)
    hits = sum(row["hit"] for row in choices)
    severe = sum(row["high_cost"] for row in choices)
    cost = math.fsum(row["normalized_cost"] for row in choices)
    return dict(turns=len(records), choice_turns=n, forced_turns=len(records) - n, hits=hits, high_cost=severe,
                all_equal_choices=sum(row["all_equal"] for row in choices),
                near_tie_choices=sum(not row["all_equal"] and len(row["best_actions"]) > 1 for row in choices),
                hit_rate=hits / n if n else None, high_cost_rate=severe / n if n else None,
                mean_normalized_cost=cost / n if n else None)


def _combined(tallies):
    eligible = [row for row in tallies if row["choice_turns"]]
    count = {name: sum(row[name] for row in tallies)
             for name in ("turns", "choice_turns", "forced_turns", "hits", "high_cost",
                          "all_equal_choices", "near_tie_choices")}
    n = count["choice_turns"]
    macro = {key: _optional_mean([row[key] for row in eligible])
             for key in ("hit_rate", "high_cost_rate", "mean_normalized_cost")}
    pooled = dict(hit_rate=count["hits"] / n if n else None, high_cost_rate=count["high_cost"] / n if n else None,
                  mean_normalized_cost=(math.fsum(row["choice_turns"] * row["mean_normalized_cost"]
                                                 for row in eligible) / n if n else None))
    turns = count["turns"]
    including_forced = dict(hit_rate=(count["hits"] + count["forced_turns"]) / turns if turns else None,
                            high_cost_rate=count["high_cost"] / turns if turns else None)
    return dict(**count, eligible_games=len(eligible), game_mean=macro, pooled=pooled,
                pooled_including_forced=including_forced)


def _buckets(records):
    return {"all": _tally(records), **{stage: _tally([r for r in records if r["stage"] == stage]) for stage in STAGES},
            "tile128": _tally([r for r in records if r["max_tile"] == 128])}


def _first_high(records):
    first = next((r for r in records if r["high_cost"]), None)
    keys = ("turn", "stage", "max_tile", "action", "teacher_action", "raw_gap", "normalized_cost")
    return {key: first[key] for key in keys} if first else None


def _game(result, steps):
    first128 = next((row["turn"] for row in steps if row["reached_tile"] >= 128), None)
    first256 = next((row["turn"] for row in steps if row["reached_tile"] >= 256), None)
    tail = steps[-TAIL_TURNS:]
    terminal = result["stop"] == "terminal"
    return dict(seed=result["seed"], turns=result["turn"], score=result["score"], max_tile=result["max_tile"],
                stop=result["stop"], buckets=_buckets(steps), first_high=_first_high(steps),
                first_high_at_128=_first_high([row for row in steps if row["max_tile"] == 128]),
                first_128_turn=first128, first_256_turn=first256,
                turns_128_to_256=first256 - first128 if first256 is not None else None,
                terminal_tail=_tally(tail) if terminal else None)


def _shape(empty_cells, legal_actions):
    return dict(rows=len(empty_cells), empty_cells={str(k): v for k, v in sorted(Counter(empty_cells).items())},
                median_empty_cells=median(empty_cells) if empty_cells else None,
                legal_actions={str(k): v for k, v in sorted(Counter(legal_actions).items())},
                forced_turns=sum(n == 1 for n in legal_actions))


def _arm_summary(games, steps):
    buckets = {tag: _combined([game["buckets"][tag] for game in games]) for tag in BUCKETS}
    terminal = [game for game in games if game["terminal_tail"] and game["terminal_tail"]["choice_turns"]]
    errors = [game["first_high"] for game in games if game["first_high"]]
    at_128 = [game for game in games if game["first_128_turn"] is not None]
    progressed = [game for game in at_128 if game["first_256_turn"] is not None]
    stalled = [game for game in at_128 if game["first_256_turn"] is None]
    counts, witnesses = Counter(), defaultdict(set)
    tile128 = [row for row in steps if row["max_tile"] == 128]
    for row in tile128:
        if row["high_cost"]:
            key = f"{row['action']}->{row['teacher_action']}"
            counts[key] += 1
            witnesses[key].add(row["seed"])
    return dict(
        games=len(games), buckets=buckets, per_seed=games,
        tile128_shape=_shape([row["empty_cells"] for row in tile128], [row["legal_actions"] for row in tile128]),
        first_high=dict(games=len(errors), median_turn=median([r["turn"] for r in errors]) if errors else None,
                        median_raw_gap=median([r["raw_gap"] for r in errors]) if errors else None),
        transition_128_to_256=dict(reached_128=len(at_128), reached_256=len(progressed),
                                  fraction=len(progressed) / len(at_128) if at_128 else None,
                                  median_turns=median([g["turns_128_to_256"] for g in progressed]) if progressed else None,
                                  reached_256_tile128=_combined([g["buckets"]["tile128"] for g in progressed]),
                                  stalled_tile128=_combined([g["buckets"]["tile128"] for g in stalled])),
        terminal_last_turns=dict(window=TAIL_TURNS, choice_games=len(terminal),
                                last=_combined([g["terminal_tail"] for g in terminal]),
                                same_games_whole=_combined([g["buckets"]["all"] for g in terminal])),
        high_cost_128_patterns=[dict(actual_to_teacher=key, turns=value, games=len(witnesses[key]))
                                for key, value in counts.most_common()],
    )


def _differences(left, right):
    per_stage = {}
    for tag in BUCKETS:
        pairs = [(a["buckets"][tag], b["buckets"][tag]) for a, b in zip(left, right, strict=True)
                 if a["buckets"][tag]["choice_turns"] and b["buckets"][tag]["choice_turns"]]
        per_stage[tag] = dict(
            games=len(pairs),
            **{key: _optional_mean([b[key] - a[key] for a, b in pairs])
               for key in ("hit_rate", "high_cost_rate", "mean_normalized_cost")},
        )
    return dict(direction="teacher-4000-kl0 minus scale-4000-kl0", by_bucket=per_stage)


def _panel(round10, parent, evidence):
    files = parent["artifacts"]
    panel_path = _pin(round10 / "data" / "panel.jsonl", evidence, files["data/panel.jsonl"])
    result_path = _pin(round10 / "panel" / "result.json", evidence, parent["panel_result_sha256"],
                       files["panel/result.json"])
    archived = _json(result_path)
    pred_path = _pin(round10 / "panel" / "predictions.json", evidence, archived["predictions_sha256"],
                     files["panel/predictions.json"])
    rows, predictions = read(panel_path), _json(pred_path)
    if (archived["status"] != "completed" or archived["identity"] != parent["identity"]
            or archived["final_test_seeds_used"] != 0 or archived["panel_data_sha256"] != digest(panel_path)
            or len(rows) != len(predictions) or len(rows) != 1000):
        raise ValueError("Expected the sealed independent 1,000-board teacher panel")
    groups = {arm: defaultdict(list) for arm in ARMS}
    for index, (row, pred) in enumerate(zip(rows, predictions, strict=True)):
        board = flatten(row["board"])
        if (pred["index"] != index or any(pred[k] != row[k] for k in
                ("episode_seed", "ply", "board", "stage", "max_tile", "valid_moves", "best_actions"))
                or row["valid_moves"] != legal(board)):
            raise ValueError(f"Panel row or prediction ordering differs at {index}")
        for arm, key in zip(ARMS, ("baseline", "pure_teacher"), strict=True):
            pred_row = pred[key]
            probabilities = dict(zip(row["valid_moves"], pred_row["probabilities"], strict=True))
            expected_pick = _chosen_action(row["valid_moves"], _policy_probabilities(row["valid_moves"], probabilities))
            label = _judgment(row["valid_moves"], expected_pick, row["action_values"])
            if (pred_row["predicted"] != expected_pick or pred_row["best_hit"] != label["hit"]
                    or row["best_actions"] != label["best_actions"] or row["action"] != label["teacher_action"]):
                raise ValueError(f"Panel prediction or teacher label differs at {index}")
            groups[arm][row["episode_seed"]].append(dict(**label, stage=row["stage"], max_tile=max(board)))
    arms = {}
    for arm, key in zip(ARMS, ("baseline", "pure_teacher"), strict=True):
        by_game = [_buckets(group) for group in groups[arm].values()]
        arms[arm] = {tag: _combined([b[tag] for b in by_game]) for tag in BUCKETS}
        for stage in STAGES:
            actual, original = arms[arm][stage]["pooled"], archived[key]["stages"][stage]
            if (not math.isclose(actual["mean_normalized_cost"], original["mean_cost"], abs_tol=1e-12)
                    or not math.isclose(actual["hit_rate"], original["best_rate"], abs_tol=1e-12)):
                raise ValueError(f"Panel summary differs from its archived {key} metrics")
    tile128 = [row for row in rows if row["max_tile"] == 128]
    return dict(rows=len(rows), independent_games=len(groups[ARMS[0]]), arms=arms,
                tile128_shape=_shape([row["empty_count"] for row in tile128],
                                     [len(row["valid_moves"]) for row in tile128]))


def _coverage(round10, plan, parent, evidence):
    pure = _pin(round10 / "data" / "train.jsonl", evidence, parent["artifacts"]["data/train.jsonl"])
    mix = Path(plan["mixed_run"]) / "data" / "train-4000.jsonl"
    _pin(mix, evidence, plan["source_files"][str(mix)])
    summary = {}
    for arm, path in zip(ARMS, (mix, pure), strict=True):
        rows = read(path)
        tile128 = [row for row in rows if row["max_tile"] == 128]
        summary[arm] = dict(training_rows=len(rows), max128_training_rows=len(tile128),
                            training_tile128_shape=_shape([row["empty_count"] for row in tile128],
                                                          [len(row["valid_moves"]) for row in tile128]))
    return summary


def _old_steps(out, teacher_sha):
    report_path, steps_path = out / "report-10.json", out / "steps-10.jsonl"
    if not report_path.is_file():
        return {}
    report = _json(report_path)
    if (report["status"] != "completed" or report["seeds"] != list(OLD_SEEDS)
            or report["teacher_dll_sha256"] != teacher_sha or report["steps_sha256"] != digest(steps_path)
            or any(digest(path) != sha for path, sha in report["source_sha256"].items())):
        raise ValueError("The ten-game diagnosis source or teacher evidence changed")
    rows = read(steps_path)
    index = {(row["arm"], row["seed"], row["turn"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate old ten-game diagnostic step")
    return index


def run(round10, round11, games):
    """Write a ten-game or 30-game diagnostic in the continuation's own directory."""
    round10, round11 = Path(round10).resolve(), Path(round11).resolve()
    if games not in (10, 30) or round11.is_relative_to(round10) or round10.is_relative_to(round11):
        raise ValueError("Expected separate runs and exactly ten or 30 games per head")
    out = round11 / "diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != out:
        raise ValueError("Diagnostic output must remain in the continuation folder")
    with prep.RunLock(out):
        return _run_locked(round10, round11, out, games)


def _run_locked(round10, round11, out, games):
    evidence = {}
    parent = _json(_pin(round10 / "result.json", evidence))
    if parent["status"] != "completed" or parent["final_test_seeds_used"] != 0:
        raise ValueError("Expected the completed Round 10 experiment with the final test reserved")
    artifacts = parent["artifacts"]
    plan = _json(_pin(round10 / "data" / "plan.json", evidence, artifacts["data/plan.json"]))
    manifest = _json(_pin(round10 / "data" / "manifest.json", evidence, artifacts["data/manifest.json"]))
    if (plan["teacher_depth"] != 3 or plan["tie_range_fraction"] != TIE_FRACTION
            or manifest["teacher_dll_sha256"] != plan["teacher_dll_sha256"]):
        raise ValueError("Expected the same qualified depth-three teacher as the independent panel")
    teacher_dir = Path(plan["teacher_dir"])
    _pin(teacher_dir / "teacher.dll", evidence, plan["teacher_dll_sha256"])
    _pin(teacher_dir / "manifest.json", evidence)
    teacher = Teacher(teacher_dir, plan["teacher_depth"])
    reserved = prep.load_plan(Path(plan["preparation"]))
    final = reserved["seeds"]["final_test"]
    if (len(set(final)) != 500 or set(OLD_SEEDS + NEW_SEEDS).intersection(final)
            or prep.identity(final) != plan["final_test_seed_list_sha256"] or plan["gameplay_seeds"] != list(OLD_SEEDS)):
        raise ValueError("Diagnosis seed range does not match its isolated development design")

    old = _resolve_gameplay(round10, OLD_SEEDS, evidence, artifacts)
    batches = [(old, OLD_SEEDS, artifacts)]
    if games == 30:
        new = _resolve_gameplay(round11, NEW_SEEDS, evidence)
        if new[1]["checkpoint_files"] != old[1]["checkpoint_files"]:
            raise ValueError("Continuation used different policy checkpoints")
        batches.append((new, NEW_SEEDS, None))
    previous = _old_steps(out, plan["teacher_dll_sha256"]) if games == 30 else {}
    reused = 0
    episodes, steps, cache = {arm: [] for arm in ARMS}, [], {}
    for arm in ARMS:
        for batch, seeds, hashes in batches:
            for seed in seeds:
                result, moves = _read_sequence(batch, arm, seed, evidence, hashes)
                labels = []
                for move in moves:
                    board = flatten(move["before"])
                    identity = (arm, seed, move["turn"])
                    saved = previous.pop(identity, None)
                    if saved:
                        values = saved["teacher_values"]
                        if cache.setdefault(board, values) != values:
                            raise ValueError("Conflicting reused teacher values for an exact board")
                        reused += 1
                    else:
                        if board not in cache:
                            cache[board] = teacher.values(board)
                        values = cache[board]
                    label = _step(arm, seed, move, values)
                    if saved and saved != label:
                        raise ValueError(f"Reused step does not match its trajectory: {arm}/{seed}/{move['turn']}")
                    labels.append(label)
                steps.extend(labels)
                episodes[arm].append(_game(result, labels))
    if previous:
        raise ValueError("Unused rows in the old ten-game teacher-scoring evidence")
    panel = _panel(round10, parent, evidence)
    coverage = _coverage(round10, plan, parent, evidence)
    steps_path = out / f"steps-{games}.jsonl"
    if steps_path.exists():
        if read(steps_path) != steps:
            raise ValueError(f"Existing diagnostic steps differ: {steps_path}")
    else:
        _atomic_jsonl(steps_path, steps)
    summary = dict(
        schema_version=1, status="completed", games_per_arm=games, seeds=list(OLD_SEEDS + NEW_SEEDS)[:games],
        final_test_seeds_used=0, teacher_depth=plan["teacher_depth"], teacher_dll_sha256=plan["teacher_dll_sha256"],
        choice_rule=dict(minimum_legal_actions=2, near_tie_fraction_of_legal_value_span=TIE_FRACTION,
                         all_equal_actions="all actions hit at zero cost", forced_actions="hit at zero cost; primary rates exclude them",
                         high_cost_floor=HIGH_COST, cost_formula="zero on best set; otherwise (best - chosen) / (best - worst)"),
        sample_rule="Per-game mean gives each game with a choice in the bucket equal weight. "
                    "Paired bucket differences include only seeds where both heads made a choice in that bucket. "
                    "Own-rollout comparisons are descriptive because heads can visit different boards.",
        arms={arm: _arm_summary(episodes[arm], [row for row in steps if row["arm"] == arm]) for arm in ARMS},
        paired_on_seed=_differences(episodes[ARMS[0]], episodes[ARMS[1]]),
        teacher_panel=panel, training_coverage=coverage,
        teacher_cache=dict(exact_oriented_boards=len(cache), d4_board_classes=len({d4(board) for board in cache}),
                           steps_scored=len(steps), old_steps_reused=reused),
        steps_path=str(steps_path), steps_sha256=digest(steps_path), analysis_code_sha256=digest(Path(__file__)),
        source_sha256=evidence,
    )
    if any(digest(path) != value for path, value in evidence.items()):
        raise ValueError("A source artifact changed during read-only diagnosis")
    lock_json(out / f"report-{games}.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round10", type=Path, required=True)
    parser.add_argument("--round11", type=Path, required=True)
    parser.add_argument("--games", type=int, choices=(10, 30), required=True)
    args = parser.parse_args()
    result = run(args.round10, args.round11, args.games)
    print(json.dumps({k: result[k] for k in ("status", "games_per_arm", "steps_sha256", "teacher_cache",
                                             "final_test_seeds_used")}), flush=True)


if __name__ == "__main__":
    main()

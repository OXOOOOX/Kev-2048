"""Collect and publish pure depth-three teacher boards for the Round 10 comparison."""

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import random
import time

from . import preparation as prep
from .data import digest, read, write
from .game import d4, flatten
from .improve import lock_json
from .prepared_data import STAGES, _atomic_jsonl, _candidate, _Dinic, stage_for
from .teacher import Teacher


TRAIN_TARGET = {"early": 1200, "middle": 1200, "late": 1600}
PANEL_TARGET = {"early": 300, "middle": 300, "late": 400}
TRAIN_REUSED = 180
TRAIN_GAMES = 240
DEV_PREVIOUS = 80
PANEL_GAMES = 60
GAMEPLAY_SEEDS = tuple(range(2711239100, 2711239110))
ORDER_SEED = 96729100


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _paths(out, preparation, mixed_run):
    out, preparation, mixed_run = (Path(path).resolve() for path in (out, preparation, mixed_run))
    for source in (preparation, mixed_run):
        if out.is_relative_to(source) or source.is_relative_to(out):
            raise ValueError("Round 10 teacher output must be separate from its archived sources")
    return out, preparation, mixed_run


def _original_episode_dirs(preparation, split):
    folder = preparation / "episodes" / split / "teacher"
    return {int(path.name) for path in folder.iterdir()
            if path.is_dir() and path.name.isdecimal() and any(path.iterdir())}


def _source_plan(preparation, mixed_run):
    source = prep.load_plan(preparation)
    depth = prep.selected_teacher(preparation, source)
    if depth != 3 or source["targets"]["tie_range_fraction"] != .01:
        raise ValueError("Expected the qualified depth-three teacher and original near-tie rule")
    training = source["seeds"]["train/teacher"][:TRAIN_GAMES]
    old_dev = source["seeds"]["dev/teacher"][:DEV_PREVIOUS]
    panel = source["seeds"]["dev/teacher"][DEV_PREVIOUS:DEV_PREVIOUS + PANEL_GAMES]
    final = source["seeds"]["final_test"]
    all_reserved = {seed for group in source["seeds"].values() for seed in group}
    use = [*training, *panel, *GAMEPLAY_SEEDS]
    if (len(training) != TRAIN_GAMES or len(panel) != PANEL_GAMES or len(set(use)) != len(use)
            or len(set(final)) != 500 or set(use).intersection(final)
            or set(GAMEPLAY_SEEDS).intersection(all_reserved)
            or _original_episode_dirs(preparation, "train") != set(training[:TRAIN_REUSED])
            or _original_episode_dirs(preparation, "dev") != set(old_dev)):
        raise ValueError("Teacher seed reservations or archived used ranges have changed")
    library = Path(source["teacher_dir"])
    teacher = _json(library / "manifest.json")
    if digest(library / "teacher.dll") != teacher["dll_sha256"]:
        raise ValueError("The qualified teacher library changed")

    data = preparation / "dataset-v2"
    old_manifest = _json(data / "manifest.json")
    mixed_manifest = mixed_run / "data" / "manifest.json"
    mixed = _json(mixed_manifest)
    complete = _json(mixed_run / "result.json")
    if (old_manifest["status"] != "ready" or old_manifest["plan_sha256"] != digest(preparation / "plan.json")
            or mixed["status"] != "completed" or complete["status"] != "completed"
            or complete["artifacts"]["data/manifest.json"] != digest(mixed_manifest)
            or mixed["datasets"]["4000"]["stage_counts"] != TRAIN_TARGET):
        raise ValueError("Expected the original development data and the completed mixed 4k comparison")
    paths = [preparation / "plan.json", preparation / "plan-lock.json", preparation / "calibration.json",
             library / "manifest.json", library / "teacher.dll", data / "manifest.json", mixed_manifest,
             mixed_run / "result.json"]
    inputs = {str(path): digest(path) for path in paths}
    for filename, sha in old_manifest["files"].items():
        inputs[str(data / filename)] = sha
    for name in ("4000", "8000"):
        item = mixed["datasets"][name]
        inputs[str(Path(item["train_file"]))] = item["train_sha256"]
    inputs[str(Path(mixed["independent_file"]))] = mixed["independent_sha256"]
    return dict(
        schema_version=1, preparation=str(preparation), mixed_run=str(mixed_run), source_files=inputs,
        teacher_dir=str(library), teacher_depth=depth, teacher_dll_sha256=teacher["dll_sha256"],
        cap=source["cap"], perturb_probability=0, tie_range_fraction=source["targets"]["tie_range_fraction"],
        per_episode_cap=source["targets"]["per_episode_cap"], min_ply_spacing=source["targets"]["min_ply_spacing"],
        selection_seed=ORDER_SEED, train_targets=TRAIN_TARGET, panel_targets=PANEL_TARGET,
        train_reused_seeds=training[:TRAIN_REUSED], train_new_seeds=training[TRAIN_REUSED:],
        panel_seeds=panel, gameplay_seeds=list(GAMEPLAY_SEEDS),
        final_test_seed_list_sha256=prep.identity(final), final_test_seeds_used=0,
        teacher_implementation={name: digest(Path(__file__).with_name(name))
                                for name in ("preparation.py", "teacher.py", "game.py")},
    )


def _collection_tasks(out, seal, deadline):
    return [(seal["teacher_dir"], seal["teacher_depth"],
             str(out / "episodes" / split / "teacher" / str(seed)),
             seed, split, "teacher", seal["cap"], deadline, seal["perturb_probability"])
            for split, seeds in (("train", seal["train_new_seeds"]), ("dev", seal["panel_seeds"]))
            for seed in seeds]


def _collect_locked(out, seal, workers, deadline):
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Use one to six CPU teacher workers")
    tasks = _collection_tasks(out, seal, deadline)
    pending = [task for task in tasks if not (Path(task[2]) / "result.json").is_file()]
    if pending:
        prep.pool_episodes(pending, workers, "round10_teacher_collection")
    remaining = [task[3] for task in tasks if not (Path(task[2]) / "result.json").is_file()]
    if remaining:
        raise RuntimeError(f"CPU teacher collection incomplete; rerun to resume {len(remaining)} seeds")
    return dict(status="completed", train_new_games=len(seal["train_new_seeds"]),
                panel_new_games=len(seal["panel_seeds"]), final_test_seeds_used=0)


def collect(out, preparation, mixed_run, *, workers=6, deadline=None):
    """Resume the local CPU collection before constructing the matched datasets."""
    out, preparation, mixed_run = _paths(out, preparation, mixed_run)
    out.mkdir(parents=True, exist_ok=True)
    if deadline is None:
        deadline = time.time() + 900
    with prep.RunLock(out):
        seal = _source_plan(preparation, mixed_run)
        lock_json(out / "plan.json", seal)
        return _collect_locked(out, seal, workers, deadline)


def _hashed_rows(path, sha, evidence):
    actual = digest(path)
    if actual != sha:
        raise ValueError(f"Archived board file fingerprint differs: {path}")
    evidence[str(path)] = actual
    return read(path)


def _keys_and_seeds(rows, board_field="board", seed_field="episode_seed"):
    return {d4(flatten(row[board_field])) for row in rows}, {row[seed_field] for row in rows}


def _isolation(seal):
    files = seal["source_files"]
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"Sealed board source changed: {path}")
    preparation, mixed_run = (Path(seal[key]) for key in ("preparation", "mixed_run"))
    evidence = {}
    fixed, fixed_seeds = _keys_and_seeds(read(preparation / "dataset-v2" / "dev.jsonl"))
    historical, historical_seeds = set(), set()

    old_dev = preparation / "dataset-v1"
    old_manifest = _json(old_dev / "manifest.json")
    evidence[str(old_dev / "manifest.json")] = digest(old_dev / "manifest.json")
    rows = _hashed_rows(old_dev / "dev.jsonl", old_manifest["files"]["dev.jsonl"], evidence)
    keys, seeds = _keys_and_seeds(rows)
    historical.update(keys)
    historical_seeds.update(seeds)

    legacy = prep.ROOT / "data" / "stock_scale"
    old_lock = _json(legacy / "lock.json")
    evidence[str(legacy / "lock.json")] = digest(legacy / "lock.json")
    for part in ("train", "dev"):
        rows = _hashed_rows(legacy / f"{part}.jsonl", old_lock["splits"][part]["sha256"], evidence)
        keys, seeds = _keys_and_seeds(rows)
        historical.update(keys)
        historical_seeds.update(seeds)

    legacy_games = preparation.parent / "stock-gameplay-cuda"
    for arm in ("official-kev", "stock-01-cuda"):
        path = legacy_games / arm / "moves.jsonl"
        if path.is_file():
            evidence[str(path)] = digest(path)
            keys, seeds = _keys_and_seeds(read(path), board_field="before", seed_field="seed")
            historical.update(keys)
            historical_seeds.update(seeds)

    data_dir = mixed_run / "data"
    mixed = read(data_dir / "train-4000.jsonl")
    previous = (read(preparation / "dataset-v2" / "train.jsonl")
                + read(data_dir / "train-8000.jsonl") + mixed)
    manifest = _json(data_dir / "manifest.json")
    inputs_path = data_dir / "inputs.json"
    if digest(inputs_path) != manifest["dataset_inputs_sha256"]:
        raise ValueError("The archived correction-board provenance changed")
    evidence[str(inputs_path)] = manifest["dataset_inputs_sha256"]
    inputs = _json(inputs_path)
    round5 = Path(inputs["correction_data"]) / "new-boards.jsonl"
    previous += _hashed_rows(round5, inputs["files"][str(round5)], evidence)
    old_training, old_training_seeds = _keys_and_seeds(previous)
    blocked = fixed | historical
    forbidden_seeds = fixed_seeds | historical_seeds
    training_seeds = set(seal["train_reused_seeds"] + seal["train_new_seeds"])
    if (training_seeds & forbidden_seeds or set(seal["panel_seeds"]) & (forbidden_seeds | old_training_seeds)
            or set(seal["gameplay_seeds"]) & (forbidden_seeds | old_training_seeds)):
        raise ValueError("Round 10 teacher or gameplay seeds overlap a protected source")
    if len(mixed) != 4000 or Counter(row["stage"] for row in mixed) != TRAIN_TARGET:
        raise ValueError("Expected exact mixed 4k stage positions")
    return dict(files=evidence, training_blocked=blocked, panel_blocked=blocked | old_training,
                fixed_stopping_boards=len(fixed), historical_boards=len(historical),
                previous_training_boards=len(old_training), mixed=mixed)


def _replay(path, split, seed, seal):
    result, rows = prep.verify_episode(path, dict(
        seed=seed, split=split, source_policy="teacher", cap=seal["cap"],
        teacher_depth=seal["teacher_depth"], teacher_dll_sha256=seal["teacher_dll_sha256"]))
    for row in rows:
        values, moves = row["action_values"], row["legal_moves"]
        if (row["perturbed"] is not False or row["probabilities"] is not None or not isinstance(values, dict)
                or set(values) != set(moves) or any(not math.isfinite(value) for value in values.values())
                or row["action"] != max(moves, key=values.__getitem__)):
            raise ValueError(f"Non-teacher action or invalid teacher labels in {path}, turn {row['turn']}")
    return result, rows


def _locations(out, seal, split):
    if split == "train":
        yield from ((seed, Path(seal["preparation"])) for seed in seal["train_reused_seeds"])
        seeds = seal["train_new_seeds"]
    else:
        seeds = seal["panel_seeds"]
    yield from ((seed, out) for seed in seeds)


def _episode(path, root, result, out):
    trace = (path / "moves.jsonl").relative_to(root).as_posix()
    return dict(result=result, path=path, episode_id=trace, trace_rel=trace,
                trace_sha256=result["moves_sha256"],
                trace_source="round10_data" if root == out else "preparation")


def _trace_summary(episode):
    result = episode["result"]
    return dict(
        episode_seed=result["seed"], split=result["split"], trace_source=episode["trace_source"],
        trace_rel=episode["trace_rel"], moves_sha256=episode["trace_sha256"],
        result_sha256=digest(episode["path"] / "result.json"), turn=result["turn"], stop=result["stop"],
    )


def _pool(out, seal, split, blocked):
    locations = sorted(_locations(out, seal, split), key=lambda item: prep.identity([ORDER_SEED, split, item[0]]))
    used = set(blocked)
    candidates, traces = {}, {}
    for seed, root in locations:
        path = root / "episodes" / split / "teacher" / str(seed)
        result, rows = _replay(path, split, seed, seal)
        episode = _episode(path, root, result, out)
        traces[str(seed)] = _trace_summary(episode)
        groups = {stage: [] for stage in STAGES}
        last_ply = -seal["min_ply_spacing"]
        for move in rows:
            ply = move["turn"] - 1
            if len(move["legal_moves"]) < 2 or ply - last_ply < seal["min_ply_spacing"]:
                continue
            board = flatten(move["before"])
            stage = stage_for(board)
            if stage is None:
                continue
            key = d4(board)
            if key in used:
                continue
            groups[stage].append(move)
            used.add(key)
            last_ply = ply
        if any(groups.values()):
            candidates[seed] = (episode, groups)
    return candidates, traces


def _quota(candidates, targets, cap):
    """Fill exact phase counts while giving every eligible episode a board."""
    seeds = list(candidates)
    stage_nodes = {stage: len(seeds) + i + 2 for i, stage in enumerate(STAGES)}
    preferred = {seed: next(stage for stage in reversed(STAGES) if candidates[seed][1][stage]) for seed in seeds}
    reserved = Counter(preferred.values())
    remaining = {stage: targets[stage] - reserved[stage] for stage in STAGES}
    if any(value < 0 for value in remaining.values()):
        raise ValueError("Too many reserved teacher episodes for a phase quota")
    flow, edges = _Dinic(len(seeds) + len(STAGES) + 2), {}
    for node, seed in enumerate(seeds, start=2):
        flow.add_edge(0, node, cap - 1)
        for stage in STAGES:
            count = len(candidates[seed][1][stage]) - int(stage == preferred[seed])
            edges[seed, stage] = flow.add_edge(node, stage_nodes[stage], count)
    for stage in STAGES:
        flow.add_edge(stage_nodes[stage], 1, remaining[stage])
    if flow.max_flow(0, 1) != sum(remaining.values()):
        return None
    return {(seed, stage): edge[3] - edge[1] + int(stage == preferred[seed]) for (seed, stage), edge in edges.items()}


def _spread(rows, count):
    if count == 1:
        return [rows[len(rows) // 2]]
    return [rows[round(i * (len(rows) - 1) / (count - 1))] for i in range(count)]


def _select(candidates, targets, seal):
    if not candidates:
        raise ValueError("No eligible teacher board candidates")
    target = sum(targets.values())
    first_cap = math.ceil(target / len(candidates))
    for cap in range(first_cap, seal["per_episode_cap"] + 1):
        allocation = _quota(candidates, targets, cap)
        if allocation is not None:
            break
    else:
        capacity = {stage: sum(len(groups[stage]) for _, groups in candidates.values()) for stage in STAGES}
        raise ValueError(f"Teacher seed pool cannot satisfy exact phase quotas: {capacity}")
    result = []
    plan = dict(targets=dict(tie_range_fraction=seal["tie_range_fraction"]))
    for seed, (episode, groups) in candidates.items():
        for stage in STAGES:
            count = allocation[seed, stage]
            for move in _spread(groups[stage], count):
                row = _candidate(episode, move, None, plan)
                row["trace_source"] = episode["trace_source"]
                result.append(row)
    return result, cap


def _order(selected, stage_order=None):
    rng = random.Random(ORDER_SEED)
    if stage_order is None:
        rng.shuffle(selected)
        return selected
    groups = {stage: [row for row in selected if row["stage"] == stage] for stage in STAGES}
    for rows in groups.values():
        rng.shuffle(rows)
    pending = {stage: deque(groups[stage]) for stage in STAGES}
    ordered = [pending[stage].popleft() for stage in stage_order]
    if any(pending.values()):
        raise ValueError("Teacher training cannot preserve every mixed 4k stage position")
    return ordered


def _audit_rows(rows, targets, split, seal, trace_map, blocked, teacher):
    if len(rows) != sum(targets.values()) or Counter(row["stage"] for row in rows) != targets:
        raise ValueError(f"Published {split} size or stage counts differ")
    by_seed = defaultdict(list)
    seen = set()
    for row in rows:
        board = flatten(row["board"])
        seed, key = row["episode_seed"], d4(board)
        trace = trace_map[str(seed)]
        values = teacher.values(board)
        if (row["split"] != split or row["source_policy"] != "teacher" or row["stage"] != stage_for(board)
                or key in blocked or key in seen or tuple(row["d4_canonical"]) != key
                or row["trace_source"] != trace["trace_source"] or row["trace_rel"] != trace["trace_rel"]
                or row["trace_sha256"] != trace["moves_sha256"] or row["episode_id"] != trace["trace_rel"]
                or not 0 <= row["ply"] < trace["turn"] or values != row["action_values"]
                or list(values) != row["valid_moves"] or not row["source_best_hit"]):
            raise ValueError(f"Published {split} row failed isolation, trace or teacher checks: {seed}/{row['ply']}")
        seen.add(key)
        by_seed[seed].append(row["ply"])
    for plies in by_seed.values():
        ordered = sorted(plies)
        if (len(ordered) > seal["per_episode_cap"]
                or any(right - left < seal["min_ply_spacing"] for left, right in zip(ordered, ordered[1:]))):
            raise ValueError(f"Published {split} rows exceeded the per-game cap or spacing")
    return seen


def _audit(out, seal, isolation, traces, train, panel):
    teacher = Teacher(seal["teacher_dir"], seal["teacher_depth"])
    train_seeds = {row["episode_seed"] for row in train}
    panel_seeds = {row["episode_seed"] for row in panel}
    if (train_seeds != set(seal["train_reused_seeds"] + seal["train_new_seeds"])
            or panel_seeds != set(seal["panel_seeds"]) or train_seeds & panel_seeds
            or [row["stage"] for row in train] != [row["stage"] for row in isolation["mixed"]]):
        raise ValueError("Published teacher seed coverage or mixed 4k phase positions differ")
    panel_keys = _audit_rows(panel, PANEL_TARGET, "dev", seal, traces["dev"], isolation["panel_blocked"], teacher)
    _audit_rows(train, TRAIN_TARGET, "train", seal, traces["train"],
                isolation["training_blocked"] | panel_keys, teacher)


def _verify_traces(out, seal, traces, train, panel):
    plan = dict(targets=dict(tie_range_fraction=seal["tie_range_fraction"]))
    for split, table in (("train", train), ("dev", panel)):
        by_seed = defaultdict(list)
        for row in table:
            by_seed[row["episode_seed"]].append(row)
        locations = dict(_locations(out, seal, split))
        if set(traces[split]) != {str(seed) for seed in locations}:
            raise ValueError("Teacher trajectory manifest differs from sealed seed scope")
        for seed, root in locations.items():
            path = root / "episodes" / split / "teacher" / str(seed)
            result, moves = _replay(path, split, seed, seal)
            episode = _episode(path, root, result, out)
            if _trace_summary(episode) != traces[split][str(seed)]:
                raise ValueError(f"Teacher trajectory fingerprint changed: {path}")
            for row in by_seed[seed]:
                label = _candidate(episode, moves[row["ply"]], None, plan)
                if dict(label, trace_source=episode["trace_source"]) != row:
                    raise ValueError(f"Teacher board differs from the exact trace row: {seed}/{row['ply']}")


def _input_record(out, isolation):
    return dict(plan_sha256=digest(out / "plan.json"), trajectories_sha256=digest(out / "traces.json"),
                other_isolation_files=isolation["files"],
                implementation_sha256={name: digest(Path(__file__).with_name(name))
                                       for name in ("round10_data.py", "prepared_data.py")})


def _table_summary(out, filename, rows):
    episodes = Counter(row["episode_seed"] for row in rows)
    return dict(path=str(out / filename), rows=len(rows), stage_counts=dict(Counter(row["stage"] for row in rows)),
                source_counts=dict(Counter(row["source_policy"] for row in rows)), seeds=sorted(episodes),
                episodes=len(episodes), most_rows_per_episode=max(episodes.values()),
                max_tile_counts={str(tile): n for tile, n in sorted(Counter(row["max_tile"] for row in rows).items())})


def _report(out, seal, isolation, train, panel):
    train_summary = _table_summary(out, "train.jsonl", train)
    origins = Counter(row["trace_source"] for row in train)
    mixed = isolation["mixed"]
    train_summary.update(
        archived_teacher_rows=origins["preparation"], newly_collected_teacher_rows=origins["round10_data"],
        stage_aligned_with_mixed_4k_at_every_index=True,
        mixed_4k_overlap=dict(
            d4_boards=len({tuple(row["d4_canonical"]) for row in train} & {tuple(row["d4_canonical"]) for row in mixed}),
            exact_boards=len({flatten(row["board"]) for row in train} & {flatten(row["board"]) for row in mixed}),
            seeds=len(set(train_summary["seeds"]) & {row["episode_seed"] for row in mixed})),
    )
    panel_summary = _table_summary(out, "panel.jsonl", panel)
    panel_summary.update(purpose="evaluation_only", used_for_training_or_early_stop=False)
    report = dict(
        schema_version=1, status="completed", files={name: digest(out / name) for name in ("train.jsonl", "panel.jsonl")},
        inputs_sha256=digest(out / "inputs.json"), plan_sha256=digest(out / "plan.json"),
        trajectories_file=str(out / "traces.json"), trajectories_sha256=digest(out / "traces.json"),
        train=train_summary, panel=panel_summary,
        teacher_depth=seal["teacher_depth"], teacher_dll_sha256=seal["teacher_dll_sha256"],
        roles=dict(training_reused_games=len(seal["train_reused_seeds"]), training_new_games=len(seal["train_new_seeds"]),
                   panel_new_games=len(seal["panel_seeds"])),
        isolation=dict(fixed_early_stop_boards=isolation["fixed_stopping_boards"],
                       historical_boards=isolation["historical_boards"],
                       previous_training_boards_excluded_from_panel=isolation["previous_training_boards"],
                       d4_distinct_within_and_across=True, game_seeds=seal["gameplay_seeds"],
                       per_episode_cap=seal["per_episode_cap"], min_ply_spacing=seal["min_ply_spacing"]),
        ordering_seed=ORDER_SEED, final_test_seeds_used=0, final_test_seed_list_sha256=seal["final_test_seed_list_sha256"],
        reproduction="python -m kev2048_release.round10_data --out DATA --preparation PREPARATION --mixed-run ROUND7",
    )
    report["identity"] = prep.identity(report)
    return report


def _verify_locked(out, seal):
    isolation = _isolation(seal)
    report = _json(out / "manifest.json")
    if (_json(out / "inputs.json") != _input_record(out, isolation)
            or any(digest(out / name) != sha for name, sha in report["files"].items())):
        raise ValueError("Round 10 dataset fingerprints or provenance changed")
    train, panel = read(out / "train.jsonl"), read(out / "panel.jsonl")
    traces = _json(out / "traces.json")
    _audit(out, seal, isolation, traces, train, panel)
    _verify_traces(out, seal, traces, train, panel)
    if report != _report(out, seal, isolation, train, panel):
        raise ValueError("Round 10 dataset manifest disagrees with verified rows")
    return report


def prepare(out, preparation, mixed_run, *, workers=6, deadline=None):
    """Prepare the 4k training boards and separate 1k evaluation-only panel."""
    out, preparation, mixed_run = _paths(out, preparation, mixed_run)
    out.mkdir(parents=True, exist_ok=True)
    if deadline is None:
        deadline = time.time() + 900
    with prep.RunLock(out):
        seal = _source_plan(preparation, mixed_run)
        lock_json(out / "plan.json", seal)
        if (out / "manifest.json").is_file():
            return _verify_locked(out, seal)
        _collect_locked(out, seal, workers, deadline)
        isolation = _isolation(seal)
        panel_pool, panel_traces = _pool(out, seal, "dev", isolation["panel_blocked"])
        panel, panel_cap = _select(panel_pool, PANEL_TARGET, seal)
        panel_keys = {tuple(row["d4_canonical"]) for row in panel}
        print(json.dumps(dict(phase="round10_teacher_panel_selected", rows=len(panel), cap=panel_cap)), flush=True)
        del panel_pool
        train_pool, train_traces = _pool(out, seal, "train", isolation["training_blocked"] | panel_keys)
        train, train_cap = _select(train_pool, TRAIN_TARGET, seal)
        print(json.dumps(dict(phase="round10_teacher_train_selected", rows=len(train), cap=train_cap)), flush=True)
        del train_pool
        train = _order(train, [row["stage"] for row in isolation["mixed"]])
        panel = _order(panel)
        traces = {"train": train_traces, "dev": panel_traces}
        lock_json(out / "traces.json", traces)
        lock_json(out / "inputs.json", _input_record(out, isolation))
        _atomic_jsonl(out / "train.jsonl", train)
        _atomic_jsonl(out / "panel.jsonl", panel)
        _audit(out, seal, isolation, traces, read(out / "train.jsonl"), read(out / "panel.jsonl"))
        report = _report(out, seal, isolation, train, panel)
        write(out / "manifest.json", report)
        return report


def verify(out, preparation, mixed_run):
    """Replay every teacher trajectory and recalculate all published board labels."""
    out, preparation, mixed_run = _paths(out, preparation, mixed_run)
    if not (out / "manifest.json").is_file():
        raise ValueError("Round 10 teacher data has no completed manifest")
    with prep.RunLock(out):
        seal = _source_plan(preparation, mixed_run)
        if _json(out / "plan.json") != seal:
            raise ValueError("Round 10 seed, teacher or source plan changed")
        return _verify_locked(out, seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--mixed-run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect-only", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    params = (args.out, args.preparation, args.mixed_run)
    if args.collect_only:
        report = collect(*params, workers=args.workers)
    elif args.verify:
        report = verify(*params)
    else:
        report = prepare(*params, workers=args.workers)
    keys = ("status", "identity", "train_new_games", "panel_new_games", "files", "final_test_seeds_used")
    print(json.dumps({key: report[key] for key in keys if key in report}), flush=True)


if __name__ == "__main__":
    main()

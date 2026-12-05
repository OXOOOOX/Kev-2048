"""Collect isolated native self-play and assemble the matched Round 12 4k set."""

import argparse
from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
import gc
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from . import experiment, gameplay, preparation as prep
from .data import digest, read, write
from .game import Game, d4, flatten, legal, nested
from .gameplay_episode import _chosen_action, _policy_probabilities
from .improve import lock_json
from .prepared_data import _atomic_jsonl, _candidate, stage_for


ARM = "teacher-4000-kl0"
POLICY = "current-kev"
FIRST_SEED = 2811230000
MAX_GAMES = 1000
BATCH_GAMES = 8
CAP = 240
TARGET_TILE = 512
STAGES = ("early", "middle")
RAW_FLOORS = {"early": 9186.25, "middle": 31651.5}
RELATIVE_FLOOR = .5
QUOTA = 250
SPACING = 5
STAGE_CAP = 8
ORDER_SEED = 96729100


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pin(path, files, *checks):
    value = digest(path)
    if any(value != sha for sha in checks):
        raise ValueError(f"Sealed Round 12 source changed: {path}")
    files[str(path)] = value
    return path


def _paths(out, round10, round11):
    out, round10, round11 = (Path(path).resolve() for path in (out, round10, round11))
    if any(out.is_relative_to(source) or source.is_relative_to(out) for source in (round10, round11)):
        raise ValueError("Round 12 data must be separate from all input runs")
    return out, round10, round11


def _source(round10, round11):
    files = {}
    completed = _json(_pin(round10 / "result.json", files))
    archive = completed["artifacts"]
    resources = _json(_pin(round10 / "resolved-config.json", files, archive["resolved-config.json"]))
    control = _json(_pin(round10 / "candidate.json", files, archive["candidate.json"]))["candidate"]
    old = _json(_pin(round10 / "gameplay" / "result.json", files, archive["gameplay/result.json"]))
    later = _json(_pin(round11 / "result.json", files))
    new = _json(_pin(round11 / "gameplay" / "result.json", files, later["new_gameplay_sha256"]))
    new_config = _json(_pin(round11 / "gameplay" / "resolved-config.json", files))
    protocol = _json(_pin(round11 / "gameplay" / "inference-plan.json", files))
    if (any(report["status"] != "completed" or report["final_test_seeds_used"] != 0
            for report in (completed, old, later, new))
            or completed["identity"] != resources["identity"] or later["initial_gameplay_sha256"] != digest(
                round10 / "gameplay" / "result.json")
            or later["identity"] != new["identity"] or new["identity"] != new_config["identity"]
            or protocol != new["inference"] or protocol["mode"] != "official_prefix_single"
            or protocol["selected_batch_size"] != 1 or control["id"] != ARM
            or control["checkpoint_files"] != new_config["checkpoint_files"][ARM]):
        raise ValueError("Expected the unchanged Round 10 teacher head and Round 11 gameplay")
    for name, sha in control["checkpoint_files"].items():
        _pin(Path(control["checkpoint"]) / name, files, sha)
    prediction = Path(control["predictions"])
    _pin(prediction, files, control["predictions_sha256"])
    base = Path(resources["config"]["base"])
    frozen = resources["frozen_files"]
    for name, sha in frozen.items():
        if name.startswith("base/"):
            _pin(base / name[5:], files, sha)

    preparation = Path(resources["config"]["preparation"])
    plan = prep.load_plan(preparation)
    _pin(preparation / "plan.json", files)
    _pin(preparation / "plan-lock.json", files)
    holdout = plan["seeds"]["final_test"]
    reserved = {seed for seeds in plan["seeds"].values() for seed in seeds}
    corpus = _json(_pin(round10 / "data" / "manifest.json", files, archive["data/manifest.json"]))
    corpus_plan = _json(_pin(round10 / "data" / "plan.json", files, corpus["plan_sha256"], archive["data/plan.json"]))
    baseline = _pin(round10 / "data" / "train.jsonl", files, corpus["files"]["train.jsonl"], archive["data/train.jsonl"])
    panel = _pin(round10 / "data" / "panel.jsonl", files, corpus["files"]["panel.jsonl"], archive["data/panel.jsonl"])
    old_data = Path(resources["config"]["data"])
    original = _json(_pin(old_data / "manifest.json", files))
    master = _pin(old_data / "train.jsonl", files, original["files"]["train.jsonl"])
    dev = _pin(old_data / "dev.jsonl", files, original["files"]["dev.jsonl"], resources["dev_file_sha256"])
    teacher_dir = Path(plan["teacher_dir"])
    teacher = _json(_pin(teacher_dir / "manifest.json", files, plan["teacher_manifest_sha256"]))
    teacher_sha = teacher["dll_sha256"]
    _pin(teacher_dir / "teacher.dll", files, teacher_sha, corpus_plan["teacher_dll_sha256"])
    if (len(set(holdout)) != 500 or prep.identity(holdout) != corpus_plan["final_test_seed_list_sha256"]
            or corpus_plan["teacher_depth"] != 3 or plan["targets"]["tie_range_fraction"] != .01):
        raise ValueError("Expected the qualified depth-three teacher and sealed disjoint final holdout")
    for root, report in ((round10, old), (round11, new)):
        count = 10 if root == round10 else 20
        if len(report["seeds"]) != count or set(report["results"]) != set(new_config["checkpoint_files"]):
            raise ValueError("Archived development cohorts differ")
        for model, episodes in report["results"].items():
            if [row["seed"] for row in episodes] != report["seeds"]:
                raise ValueError("Archived development results lost their paired order")
            reserved.update(report["seeds"])
            for episode in episodes:
                seed = episode["seed"]
                folder = root / "gameplay" / model / str(seed)
                _pin(folder / "result.json", files, report["episode_sha256"][model][str(seed)])
                _pin(folder / "moves.jsonl", files, episode["moves_sha256"])
    board_paths = [baseline, panel, master, dev]
    mixed = Path(corpus_plan["mixed_run"]) / "data"
    info = _json(_pin(mixed / "manifest.json", files))
    mixed_inputs = _json(_pin(mixed / "inputs.json", files, info["dataset_inputs_sha256"]))
    mixed_train = Path(info["datasets"]["8000"]["train_file"])
    round5 = Path(mixed_inputs["correction_data"]) / "new-boards.jsonl"
    board_paths.append(_pin(mixed_train, files, info["datasets"]["8000"]["train_sha256"]))
    board_paths.append(_pin(round5, files, mixed_inputs["files"][str(round5)]))
    legacy = prep.ROOT / "data" / "stock_scale"
    legacy_lock = _json(_pin(legacy / "lock.json", files))
    board_paths.extend(_pin(legacy / f"{part}.jsonl", files, legacy_lock["splits"][part]["sha256"])
                       for part in ("train", "dev"))
    for path in board_paths:
        reserved.update(row["episode_seed"] for row in read(path))
    if reserved.intersection(range(FIRST_SEED, FIRST_SEED + MAX_GAMES)):
        raise ValueError("Training-only collection seed range overlaps a sealed historical seed")
    return dict(
        schema_version=1, purpose="training_only", round10=str(round10), round11=str(round11),
        checkpoint=control["checkpoint"], checkpoint_files=control["checkpoint_files"],
        base=str(base), preparation=str(preparation), device="cuda", threads=resources["config"]["threads"],
        prediction_path=str(prediction), baseline=str(baseline), dev=str(dev), panel=str(panel),
        blocked_board_files=[str(path) for path in board_paths], source_files=files,
        teacher_dir=str(teacher_dir), teacher_depth=3, teacher_dll_sha256=teacher_sha,
        seed_start=FIRST_SEED, seed_limit=MAX_GAMES, batch_games=BATCH_GAMES,
        move_cap=CAP, target_tile=TARGET_TILE, max_per_stage_per_game=STAGE_CAP, min_ply_spacing=SPACING,
        tie_range_fraction=.01, raw_regret_cutoffs=RAW_FLOORS,
        minimum_normalized_regret=RELATIVE_FLOOR, per_bucket=QUOTA, selection_seed=ORDER_SEED,
        final_test_seeds_used=0, final_seed_list_sha256=prep.identity(holdout),
        development_seeds=[*old["seeds"], *new["seeds"]],
        encoding_protocol=protocol["encoder"],
    )


def _episode_root(out):
    return out / "episodes" / "train" / POLICY


def _metadata(context, seed):
    return dict(seed=seed, split="train", source_policy=POLICY, cap=CAP, target_tile=TARGET_TILE,
                device="cuda", dtype="fp32", batch_size=1, inference_mode="official_prefix_single",
                model_sha256=prep.identity(context["checkpoint_files"]),
                collection_identity=prep.identity(context))


def _stop(game):
    if max(game.state) >= TARGET_TILE:
        return "target_512"
    return prep.stop_reason(game, CAP)


def _replay(path, context, seed):
    result = _json(path / "result.json")
    if (any(result.get(k) != v for k, v in _metadata(context, seed).items())
            or result["moves_sha256"] != digest(path / "moves.jsonl")):
        raise ValueError(f"Training episode identity or checksum differs: {path}")
    game = Game.seeded(seed)
    game.seed, game.cap = seed, CAP
    rows = read(path / "moves.jsonl")
    for row in rows:
        options = legal(game.state)
        probabilities = _policy_probabilities(options, row["probabilities"])
        if _stop(game) or row["action"] != _chosen_action(options, probabilities):
            raise ValueError(f"Training policy move does not match its source: {seed}")
        expected = prep.transition(game, row["action"], probabilities=probabilities)
        expected["stop"] = _stop(game)
        if row != expected:
            raise ValueError(f"Training rollout does not replay: {seed}/{expected['turn']}")
    if (not rows or _stop(game) is None
            or (result["turn"], result["score"], result["max_tile"], result["stop"])
               != (game.turn, game.score, max(game.state), _stop(game))):
        raise ValueError(f"Training rollout lacks its exact stopping point: {seed}")
    return result, rows


def _finish(out, context, game, rows, started):
    root = _episode_root(out)
    root.mkdir(parents=True, exist_ok=True)
    path = root / str(game.seed)
    with TemporaryDirectory(dir=root, prefix=".episode-") as temporary_name:
        folder = Path(temporary_name)
        prep.jsonl(folder / "moves.jsonl", rows)
        result = dict(**_metadata(context, game.seed), turn=game.turn, score=game.score, max_tile=max(game.state),
                      stop=_stop(game), elapsed_seconds=time.perf_counter() - started,
                      moves_sha256=digest(folder / "moves.jsonl"))
        write(folder / "result.json", result)
        _replay(folder, context, game.seed)
        folder.rename(path)
    return result


class _Policy:
    """Cache only exact-board probabilities from the native single-board forward."""

    def __init__(self, context, out):
        from . import native

        self.record = native.record
        self.tok, self.model, meta = native.local_model(Path(context["base"]), Path(context["checkpoint"]), "cuda")
        if (any(parameter.requires_grad for parameter in self.model.parameters()) or self.model.head.temperature != 1.0
                or native._encoding_identity(self.tok, self.model, meta, "cuda") != context["encoding_protocol"]):
            raise ValueError("The collector's native FP32 encoder differs from the archived gameplay")
        self.cache = OrderedDict()
        self.encoded = self.hits = 0
        rows, archived = read(Path(context["dev"])), _json(Path(context["prediction_path"]))
        probes = experiment.stratified_indices(rows, maximum=32)
        actual = []
        for i in probes:
            action, probabilities = self.predict(flatten(rows[i]["board"]))
            actual.append(dict(predicted=action, probabilities=list(probabilities.values())))
        check = experiment.assert_prediction_parity([archived[i] for i in probes], actual)
        lock_json(out / "policy-parity.json", check)

    def predict(self, board):
        import torch

        if board in self.cache:
            self.cache.move_to_end(board)
            self.hits += 1
            return self.cache[board]
        options = legal(board)
        row = dict(board=nested(board), valid_moves=options)
        with torch.inference_mode():
            probabilities, = self.model.probs(self.record(self.tok, self.model, row))
            if probabilities.dtype != torch.float32:
                raise ValueError("Native single-board probability vector has unexpected dtype")
            values = _policy_probabilities(options, dict(zip(options, probabilities.cpu().tolist(), strict=True)))
        entry = (_chosen_action(options, values), values)
        self.cache[board] = entry
        self.encoded += 1
        if len(self.cache) > 65536:
            self.cache.popitem(last=False)
        return entry


def _rollout(out, context, policy, seeds, events, deadline):
    active = []
    for seed in seeds:
        game = Game.seeded(seed)
        game.seed, game.cap = seed, CAP
        active.append((game, [], time.perf_counter()))
    while active:
        remaining = []
        for game, rows, started in active:
            gameplay.check_deadline(deadline)
            action, probabilities = policy.predict(game.state)
            row = prep.transition(game, action, probabilities=probabilities)
            row["stop"] = _stop(game)
            rows.append(row)
            if row["stop"]:
                result = _finish(out, context, game, rows, started)
                events.emit("training_episode_completed", seed=game.seed, turns=game.turn, stop=result["stop"],
                            tile=result["max_tile"], encoded_boards=policy.encoded, cache_hits=policy.hits)
            else:
                remaining.append((game, rows, started))
        active = remaining


def _present(out, context):
    root = _episode_root(out)
    seeds = {int(path.name) for path in root.iterdir() if path.name.isdecimal()
             and (path / "result.json").is_file()} if root.is_dir() else set()
    sequence = list(range(FIRST_SEED, FIRST_SEED + MAX_GAMES))
    if any(seed not in sequence for seed in seeds):
        raise ValueError("Collected training seeds are outside the reserved prefix")
    prefix = 0
    while prefix < len(sequence) and sequence[prefix] in seeds:
        prefix += 1
    group_end = min(MAX_GAMES, (prefix // BATCH_GAMES + 1) * BATCH_GAMES)
    if seeds.difference(sequence[:group_end]):
        raise ValueError("Training episodes exist beyond the current prefix group")
    return seeds, prefix


def _collect_locked(out, context, until, events, deadline, on_batch=None):
    import torch
    from . import native

    seeds, prefix = _present(out, context)
    if prefix >= until:
        return prefix
    native.configure(SimpleNamespace(device="cuda", threads=context["threads"]))
    events.emit("training_loading_native", complete_games=prefix, until=until)
    policy = _Policy(context, out)
    try:
        while prefix < until:
            end = min(until, (prefix // BATCH_GAMES + 1) * BATCH_GAMES)
            series = range(FIRST_SEED + prefix, FIRST_SEED + end)
            _rollout(out, context, policy, [seed for seed in series if seed not in seeds], events, deadline)
            seeds, prefix = _present(out, context)
            events.emit("training_collection_checkpoint", complete_games=prefix, requested_games=until,
                        encoded_boards=policy.encoded, cache_hits=policy.hits)
            if on_batch is not None and on_batch(prefix):
                break
    finally:
        del policy
        gc.collect()
        torch.cuda.empty_cache()
    return prefix


def collect(out, round10, round11, until):
    """Advance the deterministic training seed prefix up to the requested count."""
    out, round10, round11 = _paths(out, round10, round11)
    if type(until) is not int or not 1 <= until <= MAX_GAMES:
        raise ValueError("Requested training prefix must have 1 to 1,000 games")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with prep.RunLock(out):
        context = _source(round10, round11)
        lock_json(out / "collection-plan.json", context)
        events = experiment.Events(out)
        manifest = out / "manifest.json"
        if manifest.is_file():
            completed = _json(manifest)
            if until > completed["prefix_games"]:
                raise ValueError("The completed training dataset has already fixed its seed prefix")
            return completed
        phase = "round12-collection:" + prep.identity(str(out))[:12]
        try:
            with prep.Budget(Path(context["preparation"]), phase, 16 * 3600) as budget:
                prefix = _collect_locked(out, context, until, events, budget.deadline)
        except gameplay.BudgetStop:
            return _budget_stop(out, context, events)
        except BaseException as error:
            _error(events, error)
            raise
        return dict(status="collection_complete", prefix_games=prefix, final_test_seeds_used=0)


def _protected(context):
    board_locks = set()
    for path in context["blocked_board_files"]:
        board_locks.update(d4(flatten(row["board"])) for row in read(Path(path)))
    development = set()
    for path in context["source_files"]:
        if Path(path).name != "moves.jsonl":
            continue
        for row in read(Path(path)):
            development.update(d4(flatten(row[key])) for key in ("before", "after"))
    if not development:
        raise ValueError("Board protection requires both models' observed development trajectories")
    return board_locks | development, dict(old_board_classes=len(board_locks),
                                           development_trajectory_classes=len(development))


def _high(row):
    return (not row["source_best_hit"] and row["normalized_teacher_regret"] >= RELATIVE_FLOOR
            and row["teacher_regret"] >= RAW_FLOORS[row["stage"]])


def _buckets(rows):
    counts = Counter(f"{row['stage']}/{'high' if _high(row) else 'ordinary'}" for row in rows)
    return {f"{stage}/{kind}": counts[f"{stage}/{kind}"] for stage in STAGES for kind in ("high", "ordinary")}


class _LabeledPrefix:
    """Label completed training games in seed order, with globally disjoint boards."""

    def __init__(self, out, context):
        from .correction_data import _Labels

        self.out, self.context = out, context
        self.blocked, self.protection = _protected(context)
        self.seen = set(self.blocked)
        self.labels = _Labels({"teacher_dir": context["teacher_dir"]}, context)
        self.plan = {"targets": {"tie_range_fraction": context["tie_range_fraction"]}}
        self.rows, self.traces = [], {}

    def update(self, prefix):
        for seed in range(FIRST_SEED + len(self.traces), FIRST_SEED + prefix):
            path = _episode_root(self.out) / str(seed)
            result, moves = _replay(path, self.context, seed)
            relative = (path / "moves.jsonl").relative_to(self.out).as_posix()
            episode = dict(result=result, path=path, episode_id=relative, trace_rel=relative,
                           trace_sha256=result["moves_sha256"])
            self.traces[str(seed)] = dict(trace_rel=relative, moves_sha256=result["moves_sha256"],
                                           result_sha256=digest(path / "result.json"), turns=result["turn"],
                                           stop=result["stop"], max_tile=result["max_tile"])
            middle = next((row["turn"] - 1 for row in moves if stage_for(flatten(row["before"])) == "middle"), None)
            for move in moves:
                board = flatten(move["before"])
                stage = stage_for(board)
                if (stage not in STAGES or len(move["legal_moves"]) < 2
                        or (stage == "early" and middle is not None and move["turn"] - 1 > middle - SPACING)):
                    continue
                key = d4(board)
                if key in self.seen:
                    continue
                self.seen.add(key)
                self.rows.append(_candidate(episode, move, self.labels, self.plan))


def _game_options(rows):
    """For each high count, maximize the spaced ordinary capacity in one game."""
    rows = sorted(rows, key=lambda row: row["ply"])
    plies = [row["ply"] for row in rows]
    rng = random.Random(ORDER_SEED + rows[0]["episode_seed"])
    tables = [{(0, 0): (0, ())}]
    for index, row in enumerate(rows):
        compatible = bisect_right(plies, row["ply"] - SPACING, hi=index)
        update = tables[-1].copy()
        high = _high(row)
        priority = row["teacher_regret"] if high else rng.random()
        for (h, n), (score, picked) in tables[compatible].items():
            if h + n >= STAGE_CAP:
                continue
            state = (h + int(high), n + int(not high))
            if state not in update or score + priority > update[state][0]:
                update[state] = (score + priority, picked + (row,))
        tables.append(update)
    options = {}
    for (h, n), (_, picked) in tables[-1].items():
        if h not in options or n > options[h][0]:
            options[h] = n, picked
    return options


def _choose_stage(rows, quota):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["episode_seed"]].append(row)
    seeds = sorted(by_seed, key=lambda seed: prep.identity([ORDER_SEED, seed]))
    options = [_game_options(by_seed[seed]) for seed in seeds]
    if (sum(max(game) for game in options) < quota
            or sum(game[0][0] for game in options) < quota
            or sum(max(h + n for h, (n, _) in game.items()) for game in options) < 2 * quota):
        return None
    # The best ordinary capacity for each possible total high count is sufficient.
    # Ordinary rows can then be thinned without losing spacing or exceeding the cap.
    best = [None for _ in range(quota + 1)]
    best[0] = (0, 0)
    history = []
    for game in options:
        updated, allocation = [None] * (quota + 1), [None] * (quota + 1)
        for h, prior in enumerate(best):
            if prior is None:
                continue
            for added, (ordinary, _) in game.items():
                next_h = h + added
                score = (prior[0] + ordinary, prior[1] + int(added > 0))
                if next_h <= quota and (updated[next_h] is None or score > updated[next_h]):
                    updated[next_h], allocation[next_h] = score, added
        history.append(allocation)
        best = updated
    if best[quota] is None or best[quota][0] < quota:
        return None
    high_left = quota
    high_rows, ordinary_rows = [], {}
    counts = Counter()
    for seed, game, allocation in reversed(list(zip(seeds, options, history, strict=True))):
        n = allocation[high_left]
        high_left -= n
        _, chosen = game[n]
        high_rows.extend(row for row in chosen if _high(row))
        ordinary_rows[seed] = [row for row in chosen if not _high(row)]
        counts[seed] = n
    ordinary = []
    for _ in range(quota):
        seed = min((seed for seed in seeds if ordinary_rows[seed]), key=counts.__getitem__)
        ordinary.append(ordinary_rows[seed].pop())
        counts[seed] += 1
    return [*high_rows, *ordinary]


def _selection(rows):
    if min(_buckets(rows).values()) < QUOTA:
        return None
    chosen = []
    for stage in STAGES:
        result = _choose_stage([row for row in rows if row["stage"] == stage], QUOTA)
        if result is None:
            return None
        chosen.extend(result)
    return sorted(chosen, key=lambda row: (row["episode_seed"], row["ply"]))


def _replacement(baseline, additions):
    """Pair the same exact tile within a stage wherever its quota permits."""
    rng = random.Random(ORDER_SEED)
    entries = []
    for stage in STAGES:
        positions = [i for i, row in enumerate(baseline) if row["stage"] == stage]
        rng.shuffle(positions)
        by_tile = defaultdict(list)
        for index in positions:
            by_tile[baseline[index]["max_tile"]].append(index)
        added = [i for i, row in enumerate(additions) if row["stage"] == stage]
        rng.shuffle(added)
        used, remaining = set(), []
        for index in added:
            target = by_tile[additions[index]["max_tile"]]
            if not target:
                remaining.append(index)
                continue
            old = target.pop()
            entries.append(dict(index=old, new_index=index))
            used.add(old)
        for old, new in zip((i for i in positions if i not in used), remaining):
            entries.append(dict(index=old, new_index=new))
    return sorted(entries, key=lambda item: item["index"])


def _publish_rows(out, context, existing, additions, replacements):
    _atomic_jsonl(out / "new-boards.jsonl", additions)
    old_lines = Path(context["baseline"]).read_bytes().splitlines(keepends=True)
    new_lines = (out / "new-boards.jsonl").read_bytes().splitlines(keepends=True)
    if (len(old_lines) != len(existing) or len(new_lines) != len(additions)
            or any(not line.endswith(b"\n") for line in old_lines)):
        raise ValueError("Round 12 uses one original JSONL record per preserved training index")
    for entry in replacements:
        old_lines[entry["index"]] = new_lines[entry["new_index"]]
    temporary = out / "train.jsonl.tmp"
    temporary.write_bytes(b"".join(old_lines))
    temporary.replace(out / "train.jsonl")


def _validate_rows(out, context, original, mixed, new, replacements, pool):
    if ((len(original), len(mixed), len(new), len(replacements)) != (4000, 4000, 1000, 1000)
            or Counter(row["stage"] for row in original)
               != {"early": 1200, "middle": 1200, "late": 1600}
            or _buckets(new) != {f"{stage}/{kind}": QUOTA for stage in STAGES for kind in ("high", "ordinary")}
            or len({entry["index"] for entry in replacements}) != 1000
            or {entry["new_index"] for entry in replacements} != set(range(1000))
            or {row["source_policy"] for row in original} != {"teacher"}):
        raise ValueError("Round 12 data does not match its fixed size, class and source quotas")
    choices = {entry["index"]: entry["new_index"] for entry in replacements}
    old_bytes = Path(context["baseline"]).read_bytes().splitlines(keepends=True)
    mixed_bytes = (out / "train.jsonl").read_bytes().splitlines(keepends=True)
    if len(old_bytes) != 4000 or len(mixed_bytes) != 4000:
        raise ValueError("Original or mixed JSONL row count differs")
    for index, row in enumerate(mixed):
        if row["stage"] != original[index]["stage"]:
            raise ValueError(f"Training phase position changed: {index}")
        if index in choices:
            if row != new[choices[index]] or row["stage"] not in STAGES:
                raise ValueError(f"Unexpected board at replacement index: {index}")
        elif row != original[index] or mixed_bytes[index] != old_bytes[index]:
            raise ValueError(f"Retained original training row or literal bytes changed: {index}")
    authenticated = {(row["episode_seed"], row["ply"]): row for row in pool.rows}
    stage_counts, plies = Counter(), defaultdict(list)
    seen = set(pool.blocked)
    for row in new:
        seed, ply = row["episode_seed"], row["ply"]
        key = d4(flatten(row["board"]))
        if (key in seen or key != tuple(row["d4_canonical"]) or row["source_policy"] != POLICY
                or row["split"] != "train" or authenticated.get((seed, ply)) != row):
            raise ValueError(f"New board leaks or is not an exact verified teacher relabel: {seed}/{ply}")
        seen.add(key)
        stage_counts[seed, row["stage"]] += 1
        plies[seed].append(ply)
    if (max(stage_counts.values()) > STAGE_CAP or any(right - left < SPACING for turns in plies.values()
            for left, right in zip(sorted(turns), sorted(turns)[1:]))):
        raise ValueError("Selected new boards exceed the per-stage cap or per-episode spacing")


def _report(out, context, original, mixed, new, replacements, pool):
    indices = [entry["index"] for entry in replacements]
    removed = set(indices)
    by_bucket = defaultdict(set)
    by_stage = Counter()
    for row in new:
        stage = row["stage"]
        by_bucket[f"{stage}/{'high' if _high(row) else 'ordinary'}"].add(row["episode_seed"])
        by_stage[row["episode_seed"], stage] += 1
    files = {name: digest(out / name) for name in ("train.jsonl", "new-boards.jsonl",
                                                   "collection-plan.json", "policy-parity.json",
                                                   "trace-seal.json")}
    report = dict(
        schema_version=1, status="completed", prefix_games=len(pool.traces), rows=len(mixed),
        final_test_seeds_used=0, final_test_seed_list_sha256=context["final_seed_list_sha256"],
        train_file=str(out / "train.jsonl"), new_boards_file=str(out / "new-boards.jsonl"), files=files,
        collection_identity=prep.identity(context), implementation_sha256=digest(Path(__file__)),
        retained_rows=len(mixed) - len(indices), new_rows=len(new),
        retained_indices=[i for i in range(len(mixed)) if i not in removed],
        replaced_indices=indices, replacement_map=replacements,
        retained_literal_rows_match=True, phase_order_matches_original=True,
        same_max_tile_replacements=sum(original[item["index"]]["max_tile"] == new[item["new_index"]]["max_tile"]
                                       for item in replacements),
        stage_counts=dict(Counter(row["stage"] for row in mixed)),
        source_counts=dict(Counter(row["source_policy"] for row in mixed)),
        original_max_tile_counts={str(k): v for k, v in sorted(Counter(row["max_tile"] for row in original).items())},
        max_tile_counts={str(k): v for k, v in sorted(Counter(row["max_tile"] for row in mixed).items())},
        selected_buckets=_buckets(new), eligible_buckets=_buckets(pool.rows),
        independent_seeds_by_bucket={key: len(value) for key, value in sorted(by_bucket.items())},
        selected_seeds=sorted({row["episode_seed"] for row in new}),
        collected_seed_range=[FIRST_SEED, FIRST_SEED + len(pool.traces) - 1],
        longest_episode_stage_sample=max(by_stage.values()),
        minimum_actual_spacing=min((right - left for turns in _plies(new).values()
                                    for left, right in zip(turns, turns[1:])), default=None),
        protection=pool.protection,
        stop_counts=dict(Counter(trace["stop"] for trace in pool.traces.values())),
        teacher_depth=context["teacher_depth"], teacher_dll_sha256=context["teacher_dll_sha256"],
        selection=dict(high_normalized_floor=RELATIVE_FLOOR, high_raw_floors=RAW_FLOORS,
                       ordinary_is_complement=True, random_seed=ORDER_SEED,
                       max_per_stage_per_game=STAGE_CAP, min_ply_spacing=SPACING),
    )
    report["identity"] = prep.identity(report)
    return report


def _plies(rows):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["episode_seed"]].append(row["ply"])
    return {seed: sorted(turns) for seed, turns in by_seed.items()}


def _verify_locked(out, context):
    old = _json(out / "manifest.json")
    source_prefix = old["prefix_games"]
    seeds, prefix = _present(out, context)
    if (old["status"] != "completed" or prefix != source_prefix or len(seeds) != prefix
            or any(digest(out / name) != sha for name, sha in old["files"].items())):
        raise ValueError("Completed Round 12 seed prefix or its files changed")
    pool = _LabeledPrefix(out, context)
    pool.update(prefix)
    if _json(out / "trace-seal.json") != pool.traces:
        raise ValueError("Saved Round 12 training trajectories changed")
    original = read(Path(context["baseline"]))
    mixed, new = (read(out / name) for name in ("train.jsonl", "new-boards.jsonl"))
    selection = _selection(pool.rows)
    replacements = _replacement(original, new)
    if selection != new or replacements != old["replacement_map"]:
        raise ValueError("Saved Round 12 selection or replacement indices changed")
    _validate_rows(out, context, original, mixed, new, replacements, pool)
    if old != _report(out, context, original, mixed, new, replacements, pool):
        raise ValueError("Saved Round 12 data manifest differs from independent verification")
    return old


def _budget_stop(out, context, events):
    _, prefix = _present(out, context)
    events.emit("training_collection_budget_stop", status="stopped", complete_games=prefix)
    return dict(status="budget_stopped", prefix_games=prefix, resume_required=True, final_test_seeds_used=0)


def _error(events, error):
    events.emit("training_collection_error", status="error", error_type=type(error).__name__, message=str(error)[:500])


def prepare(out, round10, round11):
    """Collect the shortest checked seed prefix with all four strict quotas, then publish."""
    out, round10, round11 = _paths(out, round10, round11)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with prep.RunLock(out):
        context = _source(round10, round11)
        lock_json(out / "collection-plan.json", context)
        if (out / "manifest.json").is_file():
            return _verify_locked(out, context)
        events = experiment.Events(out)
        try:
            return _prepare_locked(out, context, events)
        except gameplay.BudgetStop:
            return _budget_stop(out, context, events)
        except BaseException as error:
            _error(events, error)
            raise


def _prepare_locked(out, context, events):
    pool = _LabeledPrefix(out, context)
    selected = None

    def assess(prefix):
        nonlocal selected
        pool.update(prefix)
        selected = _selection(pool.rows)
        events.emit("training_board_quota_check", complete_games=prefix, eligible_buckets=_buckets(pool.rows),
                    strict_selection_ready=selected is not None)
        return selected is not None

    _, prefix = _present(out, context)
    if not assess(prefix):
        phase = "round12-collection:" + prep.identity(str(out))[:12]
        with prep.Budget(Path(context["preparation"]), phase, 16 * 3600) as budget:
            _collect_locked(out, context, MAX_GAMES, events, budget.deadline, on_batch=assess)
    if selected is None:
        raise ValueError("The authorized training seed pool did not meet all four fixed quotas")
    original = read(Path(context["baseline"]))
    replacements = _replacement(original, selected)
    _publish_rows(out, context, original, selected, replacements)
    mixed, additions = (read(out / name) for name in ("train.jsonl", "new-boards.jsonl"))
    _validate_rows(out, context, original, mixed, additions, replacements, pool)
    for path, sha in context["source_files"].items():
        if digest(path) != sha:
            raise ValueError(f"Source evidence changed during Round 12 collection: {path}")
    lock_json(out / "trace-seal.json", pool.traces)
    report = _report(out, context, original, mixed, additions, replacements, pool)
    lock_json(out / "manifest.json", report)
    events.emit("training_data_completed", status="completed", complete_games=report["prefix_games"],
                retained_rows=report["retained_rows"], new_rows=report["new_rows"], selected_buckets=report["selected_buckets"])
    return report


def verify(out, round10, round11):
    """Reconstruct the completed data from its immutable gameplay and teacher labels."""
    out, round10, round11 = _paths(out, round10, round11)
    if not (out / "manifest.json").is_file():
        raise ValueError("Round 12 has no completed dataset manifest")
    with prep.RunLock(out):
        context = _source(round10, round11)
        if _json(out / "collection-plan.json") != context:
            raise ValueError("The completed Round 12 collection plan changed")
        return _verify_locked(out, context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round10", type=Path, required=True)
    parser.add_argument("--round11", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect-until", type=int)
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.collect_until is not None:
        result = collect(args.out, args.round10, args.round11, args.collect_until)
    elif args.verify:
        result = verify(args.out, args.round10, args.round11)
    else:
        result = prepare(args.out, args.round10, args.round11)
    print(json.dumps({key: result[key] for key in ("status", "prefix_games", "final_test_seeds_used")}), flush=True)


if __name__ == "__main__":
    main()

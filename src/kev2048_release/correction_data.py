"""Collect current-policy training games and replace a small, matched part of 2k."""

from bisect import bisect_right
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import random
from statistics import median
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from . import gameplay, preparation
from .assets import FILES
from .data import digest, read, write
from .experiment import official_features, stratified_indices, subset_indices
from .game import Game, d4, flatten
from .gameplay_episode import _chosen_action, _policy_probabilities
from .prepared_data import _atomic_jsonl, _candidate, _historical_canonicals, _largest_remainder, _values_hash, stage_for
from .teacher import Teacher


SOURCE = "current-kev"
STAGES = ("early", "middle")
HISTORICAL_SOURCES = ("official", "stock")
STAGE_COUNTS = {"early": 600, "middle": 600, "late": 800}
FIRST_SEED = 2611235500
MAX_GAMES = 48
GROUP_SIZE = 4
MOVE_CAP = 240
SPACING = 5
STAGE_CAP = 6
PRIMARY = 50
FALLBACK = 40
SELECTION_SEED = 96729100


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _relative_high(row):
    return not row["source_best_hit"] and row["normalized_teacher_regret"] >= .5


def _high(row, thresholds):
    return _relative_high(row) and row["teacher_regret"] >= thresholds[row["stage"]]


def _thresholds(master):
    return {
        stage: median(row["teacher_regret"] for row in master
                      if row["stage"] == stage and row["source_policy"] in HISTORICAL_SOURCES
                      and _relative_high(row))
        for stage in STAGES
    }


def _context(config, champion, seeds, master, baseline, dev):
    prep = Path(config["preparation"])
    plan = preparation.load_plan(prep)
    seeds = list(seeds)
    reserved = {seed for group in plan["seeds"].values() for seed in group}
    if (not 1 <= len(seeds) <= MAX_GAMES or seeds != list(range(FIRST_SEED, FIRST_SEED + len(seeds)))
            or reserved.intersection(seeds)):
        raise ValueError("Correction games require the fixed independent training seed pool")
    if (len(master), len(baseline), len(dev)) != (8000, 2000, 2000):
        raise ValueError("Correction expects the original 8k master, 2k baseline and 2k development data")
    subset_indices(master, baseline)
    if Counter(row["stage"] for row in baseline) != STAGE_COUNTS:
        raise ValueError("Correction baseline must retain the original stage balance")
    if any(row["episode_seed"] in seeds for table in (master, dev) for row in table):
        raise ValueError("Correction seeds overlap a source board dataset")
    if config["device"] != "cuda" or plan["targets"]["tie_range_fraction"] != .01:
        raise ValueError("Correction requires the original native FP32 device and teacher ties")
    depth = preparation.selected_teacher(prep, plan)
    if depth != 3:
        raise ValueError("Correction expects the qualified depth-3 teacher")
    teacher_manifest = _load(Path(plan["teacher_dir"]) / "manifest.json")
    model_files = {name: digest(champion / name) for name in ("head.pt", *FILES)}
    if any(model_files[name] != digest(Path(config["checkpoint"]) / name) for name in FILES):
        raise ValueError("The current policy must share the frozen official encoder and tokenizer")
    base = Path(config["base"]).resolve()
    return dict(
        schema_version=1, purpose="training_only", seeds=seeds, move_cap=MOVE_CAP, group_size=GROUP_SIZE,
        stage_cap=STAGE_CAP, ply_spacing=SPACING, primary_per_bucket=PRIMARY, fallback_per_bucket=FALLBACK,
        selection_seed=SELECTION_SEED, minimum_normalized_regret=.5, raw_regret_cutoffs=_thresholds(master),
        champion=str(champion.resolve()), model_files=model_files, base=str(base),
        base_config_sha256=digest(base / "config.json"), device=config["device"], threads=config["threads"],
        preparation_plan_sha256=digest(prep / "plan.json"), teacher_depth=depth,
        teacher_dll_sha256=teacher_manifest["dll_sha256"],
        master_sha256=preparation.identity(master), baseline_sha256=preparation.identity(baseline),
        dev_sha256=preparation.identity(dev), runtime=preparation.runtime_identity(),
        implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in
                               ("correction_data.py", "game.py", "gameplay.py", "experiment.py", "prepared_data.py", "native.py")},
        final_test_seeds_used=0,
    ), plan


def _metadata(context):
    return dict(split="train", source_policy=SOURCE, cap=MOVE_CAP, device=context["device"],
                dtype="fp32", batch_size=1, inference_mode="official_prefix_single",
                model_sha256=preparation.identity(context["model_files"]),
                collection_identity=preparation.identity(context))


def _episode_root(out):
    return out / "episodes" / "train" / SOURCE


def _replay_policy(path, seed, metadata):
    result, rows = preparation.verify_episode(path, {**metadata, "seed": seed})
    for row in rows:
        options = row["legal_moves"]
        probabilities = _policy_probabilities(options, row["probabilities"])
        if row["action_values"] is not None or row["action"] != _chosen_action(options, probabilities):
            raise ValueError(f"Training rollout did not follow its sole policy: {seed}")
    return result, rows


def _read_episode(out, seed, metadata):
    path = _episode_root(out) / str(seed)
    result, rows = _replay_policy(path, seed, metadata)
    trace = (path / "moves.jsonl").relative_to(out).as_posix()
    return dict(result=result, rows=rows, path=path, episode_id=trace, trace_rel=trace,
                trace_sha256=result["moves_sha256"], result_sha256=digest(path / "result.json"))


def _read_episodes(out, context):
    location = _episode_root(out)
    present = {path.name for path in location.iterdir() if not path.name.startswith(".episode-")} if location.exists() else set()
    present_prefix = context["seeds"][:len(present)]
    if present != {str(seed) for seed in present_prefix}:
        raise ValueError("Completed training games must follow the fixed seed prefix")
    metadata = _metadata(context)
    return [_read_episode(out, seed, metadata) for seed in present_prefix]


def _rollout_group(out, context, engine, seeds, deadline):
    active, played = [], []
    for seed in seeds:
        game = Game.seeded(seed)
        game.seed, game.cap = seed, MOVE_CAP
        active.append(SimpleNamespace(game=game, rows=[], started=time.perf_counter()))
    while active:
        gameplay.check_deadline(deadline)
        predictions = engine.predict([(SOURCE, item) for item in active])
        remaining = []
        for item, (action, probabilities, _, _) in zip(active, predictions, strict=True):
            row = preparation.transition(item.game, action, probabilities=probabilities)
            item.rows.append(row)
            (played if row["stop"] else remaining).append(item)
        active = remaining

    metadata = _metadata(context)
    location = _episode_root(out)
    location.mkdir(parents=True, exist_ok=True)
    for item in sorted(played, key=lambda item: item.game.seed):
        path = location / str(item.game.seed)
        if path.exists():
            raise ValueError(f"Training rollout already exists: {path}")
        with TemporaryDirectory(dir=location, prefix=".episode-") as temp:
            temporary = Path(temp)
            preparation.finish_episode(temporary, item.game, item.rows, metadata, item.started)
            _replay_policy(temporary, item.game.seed, metadata)
            temporary.rename(path)
    return [_read_episode(out, seed, metadata) for seed in seeds]


class _Labels:
    def __init__(self, plan, context):
        self.teacher = Teacher(plan["teacher_dir"], context["teacher_depth"])
        self.context = context

    def values(self, board):
        values = self.teacher.values(board)
        return values, dict(source="teacher", depth=self.context["teacher_depth"],
                            teacher_dll_sha256=self.context["teacher_dll_sha256"], values_sha256=_values_hash(values))


def _blocked(master, dev):
    return _historical_canonicals() | {d4(flatten(row["board"])) for table in (master, dev) for row in table}


def _candidates(episodes, seen, labeler, plan, deadline):
    for episode in episodes:
        for move in episode["rows"]:
            gameplay.check_deadline(deadline)
            board = flatten(move["before"])
            if len(move["legal_moves"]) < 2 or stage_for(board) not in STAGES:
                continue
            key = d4(board)
            if key in seen:
                continue
            seen.add(key)
            yield _candidate(episode, move, labeler, plan)


def _episode_options(rows, thresholds):
    """For one stage of one episode, find spacing-compatible counts in both buckets."""
    rows = sorted(rows, key=lambda row: row["ply"])
    ply = [row["ply"] for row in rows]
    rng = random.Random(SELECTION_SEED + rows[0]["episode_seed"])
    tables = [{(0, 0): (0, ())}]
    for i, row in enumerate(rows):
        previous = bisect_right(ply, row["ply"] - SPACING, hi=i)
        options = tables[-1].copy()
        high = _high(row, thresholds)
        priority = row["teacher_regret"] if high else rng.random()
        for (h, n), (score, picked) in tables[previous].items():
            if h + n >= STAGE_CAP:
                continue
            key = (h + high, n + (not high))
            if key not in options or score + priority > options[key][0]:
                options[key] = (score + priority, picked + (row,))
        tables.append(options)
    return {key: pair[1] for key, pair in tables[-1].items()}


def _choose_stage(rows, quota, thresholds):
    """Meet both quotas and prefer allocations that use more distinct source games."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["episode_seed"]].append(row)
    options = [_episode_options(group, thresholds) for _, group in sorted(grouped.items())]
    if (sum(max(h for h, _ in game) for game in options) < quota
            or sum(max(n for _, n in game) for game in options) < quota
            or sum(max(h + n for h, n in game) for game in options) < quota * 2):
        return None
    states = {(0, 0): (0, None, ())}
    for game in options:
        updated = states.copy()
        for (h, n), previous in states.items():
            coverage = previous[0] + 1
            for (more_h, more_n), picked in game.items():
                key = (h + more_h, n + more_n)
                if not picked or key[0] > quota or key[1] > quota:
                    continue
                if key not in updated or updated[key][0] < coverage:
                    updated[key] = (coverage, previous, picked)
        states = updated
    state = states.get((quota, quota))
    if state is None:
        return None
    selected = []
    while state is not None:
        _, state, picked = state
        selected.extend(picked)
    return selected


def _choose(candidates, quota, thresholds):
    early = [r for r in candidates if r["stage"] == "early"]
    middle = _choose_stage([r for r in candidates if r["stage"] == "middle"], quota, thresholds)
    if middle is None:
        return None
    first_middle = {}
    for row in middle:
        seed, ply = row["episode_seed"], row["ply"]
        first_middle[seed] = min(ply, first_middle.get(seed, ply))
    early = _choose_stage([r for r in early if r["episode_seed"] not in first_middle
                           or r["ply"] <= first_middle[r["episode_seed"]] - SPACING], quota, thresholds)
    return None if early is None else sorted(early + middle, key=lambda r: (r["episode_seed"], r["ply"]))


def _mix(baseline, selected):
    """Only replace original official/stock rows in place within the same stage."""
    mixed, removed = list(baseline), []
    rng = random.Random(SELECTION_SEED)
    for stage in STAGES:
        additions = [row for row in selected if row["stage"] == stage]
        indices = []
        for source in HISTORICAL_SOURCES:
            groups = defaultdict(list)
            for i, row in enumerate(baseline):
                if row["stage"] == stage and row["source_policy"] == source:
                    groups[bool(row["crowded"]), bool(row["source_best_hit"])].append(i)
            count = len(additions) // 2
            total = sum(map(len, groups.values()))
            if total < count or len(additions) % 2:
                raise ValueError(f"Cannot replace the matched {stage}/{source} baseline rows")
            quotas = _largest_remainder(count, {k: len(v) / total for k, v in groups.items()}, sorted(groups))
            for key in sorted(groups):
                indices.extend(rng.sample(groups[key], quotas[key]))
        for i, row in zip(sorted(indices), additions, strict=True):
            mixed[i] = row
        removed.extend(indices)
    return mixed, sorted(removed)


def _bucket_counts(rows, thresholds):
    return dict(sorted(Counter(f"{r['stage']}/{'high' if _high(r, thresholds) else 'ordinary'}" for r in rows).items()))


def _verify_rows(out, context, plan, master, baseline, dev, episodes, report):
    if (report["collection_identity"] != preparation.identity(context)
            or report["episodes"] != _episode_hashes(episodes)
            or report["games"] != len(episodes) or report["moves"] != sum(len(ep["rows"]) for ep in episodes)
            or report["collection_seed_count"] != len(episodes)
            or report["final_test_seeds_used"] != 0):
        raise ValueError("Correction report no longer matches its sealed inputs and episodes")
    if report["status"] == "insufficient":
        if len(episodes) != len(context["seeds"]) or report["selected_count"] != 0 or report["artifacts"]:
            raise ValueError("Insufficient correction data must exhaust the training seed pool")
        return report
    if report["status"] != "completed" or set(report["artifacts"]) != {"new-boards.jsonl", "train-2000.jsonl"}:
        raise ValueError("Invalid completed correction dataset report")
    if any(digest(out / name) != sha for name, sha in report["artifacts"].items()):
        raise ValueError("Correction dataset changed after publication")
    selected, mixed = (read(out / name) for name in ("new-boards.jsonl", "train-2000.jsonl"))
    if (report["new_boards_file"] != str(out / "new-boards.jsonl") or report["train_file"] != str(out / "train-2000.jsonl")
            or len(selected) != report["selected_count"] or len(mixed) != len(baseline)):
        raise ValueError("Correction data pointers or counts changed")
    thresholds = context["raw_regret_cutoffs"]
    quota = len(selected) // 4
    buckets = {f"{s}/{kind}": quota for s in STAGES for kind in ("high", "ordinary")}
    if (len(selected) != quota * 4 or quota not in (PRIMARY, FALLBACK)
            or (quota == FALLBACK and len(episodes) != len(context["seeds"]))
            or _bucket_counts(selected, thresholds) != buckets or report["selected_buckets"] != buckets):
        raise ValueError("Correction quota mismatch")
    if (mixed, report["removed_baseline_indices"]) != _mix(baseline, selected):
        raise ValueError("Unmatched change to the original 2k")
    if Counter(r["stage"] for r in mixed) != STAGE_COUNTS:
        raise ValueError("Correction data lost the original stage mix")
    blocked = _blocked(master, dev)
    games = {ep["episode_id"]: ep for ep in episodes}
    by_seed, by_stage = defaultdict(list), Counter()
    labeler = _Labels(plan, context)
    for row in selected:
        board = d4(flatten(row["board"]))
        if board in blocked:
            raise ValueError("Correction data overlaps a forbidden or duplicate board")
        blocked.add(board)
        if row["episode_id"] not in games or row["episode_seed"] not in context["seeds"]:
            raise ValueError("Correction board lacks a training-only trace")
        episode = games[row["episode_id"]]
        if not 0 <= row["ply"] < len(episode["rows"]):
            raise ValueError("Correction row ply is outside its recorded game")
        if _candidate(episode, episode["rows"][row["ply"]], labeler, plan) != row:
            raise ValueError("Correction board or teacher values differ from the recorded move")
        by_seed[row["episode_seed"]].append(row["ply"])
        by_stage[row["episode_seed"], row["stage"]] += 1
    for ply in by_seed.values():
        ply.sort()
        if any(b - a < SPACING for a, b in zip(ply, ply[1:])):
            raise ValueError("Correction boards lack the minimum per-game spacing")
    if max(by_stage.values()) > STAGE_CAP:
        raise ValueError("Correction data exceeds the per-stage episode cap")
    if (report["selected_seed_count"] != len(by_seed) or report["train_stage_counts"] != STAGE_COUNTS
            or report["train_source_counts"] != Counter(r["source_policy"] for r in mixed)):
        raise ValueError("Correction data distribution differs from its report")
    return report


def _episode_hashes(episodes):
    return {str(ep["result"]["seed"]): dict(moves_sha256=ep["trace_sha256"], result_sha256=ep["result_sha256"])
            for ep in episodes}


def _write_report(out, context, plan, master, baseline, dev, episodes, candidates, selected):
    thresholds = context["raw_regret_cutoffs"]
    report = dict(status="completed" if selected else "insufficient", collection_identity=preparation.identity(context),
                  episodes=_episode_hashes(episodes), games=len(episodes), moves=sum(len(ep["rows"]) for ep in episodes),
                  collection_seed_count=len(episodes), selected_count=len(selected or []),
                  eligible_buckets=_bucket_counts(candidates, thresholds), final_test_seeds_used=0, artifacts={})
    if selected:
        mixed, removed = _mix(baseline, selected)
        names = ("train-2000.jsonl", "new-boards.jsonl")
        for name, rows in zip(names, (mixed, selected), strict=True):
            _atomic_jsonl(out / name, rows)
        report.update(removed_baseline_indices=removed, new_boards_file=str(out / names[1]), train_file=str(out / names[0]),
                      selected_buckets=_bucket_counts(selected, thresholds),
                      selected_seed_count=len({row["episode_seed"] for row in selected}),
                      train_stage_counts=dict(Counter(row["stage"] for row in mixed)),
                      train_source_counts=dict(Counter(row["source_policy"] for row in mixed)),
                      artifacts={name: digest(out / name) for name in names})
    _verify_rows(out, context, plan, master, baseline, dev, episodes, report)
    write(out / "result.json", report)
    return report


def verify(out, config, champion, seeds, master, baseline, dev):
    """Replay the complete sealed dataset and recheck teacher labels without loading Kev."""
    out, champion = Path(out).resolve(), Path(champion)
    context, plan = _context(config, champion, seeds, master, baseline, dev)
    if _load(out / "collection-config.json") != context:
        raise ValueError("Correction collection identity changed")
    return _verify_rows(out, context, plan, master, baseline, dev, _read_episodes(out, context), _load(out / "result.json"))


def run(out, config, champion, seeds, master, baseline, dev, events, deadline):
    """Use the current champion only on independent training seeds. Caller owns the budget/device."""
    out, champion = Path(out).resolve(), Path(champion)
    if (out / "result.json").exists():
        return verify(out, config, champion, seeds, master, baseline, dev)
    context, plan = _context(config, champion, seeds, master, baseline, dev)
    out.mkdir(parents=True, exist_ok=True)
    locked = out / "collection-config.json"
    if locked.exists():
        if _load(locked) != context:
            raise ValueError("Correction collection identity changed")
    else:
        if any(out.iterdir()):
            raise ValueError("Correction collection is missing its locked inputs")
        write(locked, context)
    episodes = _read_episodes(out, context)
    seeds = context["seeds"]
    labeler = _Labels(plan, context)
    seen = _blocked(master, dev)
    candidates = []
    engine = None
    try:
        candidates.extend(_candidates(episodes, seen, labeler, plan, deadline))
        while True:
            gameplay.check_deadline(deadline)
            count = len(episodes)
            if count == len(seeds) or count % GROUP_SIZE == 0:
                selected = _choose(candidates, PRIMARY, context["raw_regret_cutoffs"])
                if selected is not None or count == len(seeds):
                    if selected is None:
                        selected = _choose(candidates, FALLBACK, context["raw_regret_cutoffs"])
                    return _write_report(out, context, plan, master, baseline, dev, episodes, candidates, selected)
            if engine is None:
                from . import native

                tokenizer, model, _ = native.local_model(Path(config["base"]), champion, config["device"])
                probes = [baseline[i] for i in stratified_indices(baseline, maximum=16)]
                parity = native.parity(tokenizer, model, probes, official_features(tokenizer, model, probes))
                engine = gameplay.PolicyEngine(tokenizer, model, {SOURCE: model.head}, 1, 8192, deadline)
                events.emit("correction_policy_verified", **parity)
                del tokenizer, model
            end = min((count // GROUP_SIZE + 1) * GROUP_SIZE, len(seeds))
            batch = _rollout_group(out, context, engine, seeds[count:end], deadline)
            episodes.extend(batch)
            candidates.extend(_candidates(batch, seen, labeler, plan, deadline))
            events.emit("correction_collection", step=len(episodes), total=len(seeds), games=len(episodes),
                        moves=sum(len(ep["rows"]) for ep in episodes),
                        eligible_buckets=_bucket_counts(candidates, context["raw_regret_cutoffs"]))
    except gameplay.BudgetStop:
        return dict(status="budget_stopped", games=len(episodes), moves=sum(len(ep["rows"]) for ep in episodes),
                    selected_count=0, final_test_seeds_used=0, resume_required=True)
    finally:
        if engine is not None:
            import torch

            del engine
            gc.collect()
            torch.cuda.empty_cache()

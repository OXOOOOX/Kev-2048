"""Seal a fixed rollout panel and nested cached training subsets for Round 15."""

from collections import Counter, defaultdict
from pathlib import Path

from .data import digest, read
from .game import d4, flatten, legal
from .improve import lock_json
from .preparation import ROOT, RunLock, identity, load_plan
from .prepared_data import _atomic_jsonl, stage_for
from .round12_data import POLICY, _high
from .staged_gameplay import read_object
from .teacher import Teacher, labels


ARMS = ("teacher-4000-kl0", "onpolicy-4000-kl0")
SIZES = (64, 128, 256)
PANEL_PER_CELL = 32
EPISODE_TILE_LIMIT = 8
MIN_PLY_SPACING = 5
VALIDATION_PER_GROUP = 16
TRAIN_GROUPS = ("teacher", "strict_high")


def _pin(inputs, path, expected=None):
    path = Path(path).resolve()
    sha = digest(path)
    key = str(path)
    if (expected is not None and sha != expected) or sha != inputs.get(key, sha):
        raise ValueError(f"Round 15 input changed: {path}")
    inputs[key] = sha
    return path


def _archived_board_table(run, name, inputs):
    verification = read_object(_pin(inputs, run / "verification.json"))
    expected = (verification["primary_result_sha256"] if "primary_result_sha256" in verification
                else verification["evidence_sha256"]["result.json"])
    result = read_object(_pin(inputs, run / "result.json", expected))
    if result["status"] != "completed" or result["final_test_seeds_used"] != 0:
        raise ValueError(f"Expected a completed archive with unused final test seeds: {run}")
    return _pin(inputs, run / name, result["artifacts"][name])


def _panel_candidates(fresh, blocked, final_seeds, inputs):
    proof = read_object(_pin(inputs, fresh / "verification.json"))
    result = read_object(_pin(inputs, fresh / "result.json", proof["files_sha256"]["result.json"]))
    name = "gameplay/result.json"
    games = read_object(_pin(inputs, fresh / name, result["files"][name]))
    seeds = games["all_fresh"]["seeds"]
    if (digest(fresh / name) != proof["files_sha256"][name] or result["status"] != "completed"
            or result["games_per_arm"] != 30 or len(set(seeds)) != 30 or set(seeds) & final_seeds
            or result["final_test_seeds_used"] != 0 or set(games["results"]) != set(ARMS)):
        raise ValueError("Round 15 requires the completed paired development archive")
    cells = defaultdict(list)
    for arm in ARMS:
        if [entry["seed"] for entry in games["results"][arm]] != seeds:
            raise ValueError("A source policy is missing a paired development episode")
        for archived in games["results"][arm]:
            seed = archived["seed"]
            folder = fresh / "gameplay" / arm / str(seed)
            saved = read_object(_pin(inputs, folder / "result.json", games["episode_sha256"][arm][str(seed)]))
            if saved != archived:
                raise ValueError(f"Round 13 episode differs from its archived result: {folder}")
            trace = _pin(inputs, folder / "moves.jsonl", archived["moves_sha256"])
            for ply, move in enumerate(read(trace)):
                board = flatten(move["before"])
                options = move["legal_moves"]
                tile = max(board)
                if tile not in (64, 128) or len(options) < 2:
                    continue
                key = d4(board)
                if key in blocked:
                    continue
                if move["turn"] != ply + 1 or options != legal(board):
                    raise ValueError(f"Sealed development move lacks ordered legal actions: {trace}")
                cells[arm, tile, board.count(0) <= 2].append(
                    dict(board=move["before"], valid_moves=options, source_arm=arm, source_policy=arm,
                         source_action=move["action"], episode_seed=seed, episode_id=f"{arm}/{seed}",
                         ply=ply, stage=stage_for(board), max_tile=tile, empty_count=board.count(0),
                         crowded=board.count(0) <= 2, d4_canonical=key, trace_path=str(trace),
                         trace_sha256=archived["moves_sha256"]))
    return cells


def _select_panel(cells):
    selected, seen, plies, per_tile, supply = [], set(), defaultdict(list), Counter(), {}
    groups = sorted((arm, tile, crowded) for arm in ARMS for tile in (64, 128) for crowded in (False, True))
    for cell in groups:
        arm, tile, crowded = cell
        pool = cells[cell]
        picked = []
        for row in sorted(pool, key=lambda row: identity(["r15-panel-hash-v1", *cell,
                                                          row["episode_seed"], row["ply"] + 1])):
            episode = arm, row["episode_seed"]
            key, ply = row["d4_canonical"], row["ply"]
            if (key in seen or per_tile[episode, tile] >= EPISODE_TILE_LIMIT
                    or any(abs(ply - previous) < MIN_PLY_SPACING for previous in plies[episode])):
                continue
            picked.append(row)
            seen.add(key)
            plies[episode].append(ply)
            per_tile[episode, tile] += 1
            if len(picked) == PANEL_PER_CELL:
                break
        if len(picked) != PANEL_PER_CELL:
            raise ValueError(f"Not enough disjoint boards for fixed panel cell {cell}")
        name = f"{arm}/{tile}/{'crowded' if crowded else 'noncrowded'}"
        supply[name] = dict(eligible_rows=len(pool), eligible_d4=len({row["d4_canonical"] for row in pool}),
                            selected_rows=len(picked), episodes=len({row["episode_seed"] for row in picked}))
        selected.extend(picked)
    return selected, dict(cells=supply, episodes=len(plies), max_per_episode_tile=max(per_tile.values()),
                          minimum_ply_distance=min(b - a for times in plies.values()
                                                   for a, b in zip(sorted(times), sorted(times)[1:])))


def _label_panel(selected, teacher):
    for row in selected:
        values = teacher.values(flatten(row["board"]))
        if list(values) != row["valid_moves"]:
            raise ValueError("Teacher action order differs from its fixed rollout input")
        action, best_actions, epsilon = labels(values)
        row.update(action_values=values, best_actions=best_actions, action=action, tie_epsilon=epsilon,
                   teacher_identity=dict(source="teacher", depth=3, teacher_dll_sha256=teacher.manifest["dll_sha256"]))


def _audited_pool(rows, root, group, d3, d5):
    stable, audit = [], []
    for index, row in enumerate(rows):
        if row["max_tile"] != 64:
            continue
        if group == "strict_high" and (row["source_policy"] != POLICY or not _high(row)):
            continue
        if group == "teacher" and row["source_policy"] != group:
            raise ValueError("Original teacher archive contains another rollout policy")
        board = flatten(row["board"])
        values3, values5 = d3.values(board), d5.values(board)
        preferred3, best3, _ = labels(values3)
        preferred5, best5, _ = labels(values5)
        if (values3 != row["action_values"] or preferred3 != row["action"] or best3 != row["best_actions"]
                or list(values3) != row["valid_moves"] or list(values5) != row["valid_moves"]):
            raise ValueError(f"Archived teacher label changed at {root}:{index}")
        src = row["source_action"]
        gap5 = max(values5.values()) - values5[src]
        span5 = max(values5.values()) - min(values5.values())
        source = dict(source_run=str(root), source_index=index, learn_group=group)
        agreed = best3 == best5
        audit.append(dict(**source, episode_seed=row["episode_seed"], ply=row["ply"],
                          depth3_best_actions=best3, depth5_best_actions=best5, depth5_argmax=preferred5,
                          depth5_action_values=values5, depth5_source_relative_regret=gap5 / span5 if span5 else 0.,
                          stable=agreed))
        if agreed:
            stable.append(dict(row, **source))
    return stable, audit


def _episode_order(group, rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["episode_seed"]].append(row)
    return {seed: sorted(buckets[seed], key=lambda r: identity(["r15-learn-row-v1", group, seed, r["source_index"]]))
            for seed in sorted(buckets, key=lambda seed: identity(["r15-learn-holdout-v1", group, seed]))}


def _spread(by_episode):
    return [rows[index] for index in range(max(map(len, by_episode.values())))
            for rows in by_episode.values() if index < len(rows)]


def _split_pool(group, rows):
    by_episode = _episode_order(group, rows)
    held, count = {}, 0
    for seed, choices in by_episode.items():
        if len(rows) - count - len(choices) < max(SIZES) // 2:
            continue
        held[seed] = choices
        count += len(choices)
        if count >= VALIDATION_PER_GROUP:
            break
    if count < VALIDATION_PER_GROUP:
        raise ValueError(f"Label-stable {group} boards cannot fill the episode-separated validation")
    remaining = {seed: choices for seed, choices in by_episode.items() if seed not in held}
    return _spread(remaining), _spread(held)[:VALIDATION_PER_GROUP], dict(
        stable_rows=len(rows), stable_episodes=len(by_episode), training_eligible_rows=len(rows) - count,
        validation_eligible_rows=count, validation_excluded_episodes=sorted(held),
        eligible_training_episodes=len(remaining))


def _round_robin(left, right):
    return [row for couple in zip(left, right, strict=True) for row in couple]


def _learnability(teacher_run, onpolicy_run, teacher_rows, onpolicy_rows, d3, d5):
    training, validation, checks, audit = {}, {}, {}, []
    for group, run, rows in zip(TRAIN_GROUPS, (teacher_run, onpolicy_run), (teacher_rows, onpolicy_rows), strict=True):
        stable, assessed = _audited_pool(rows, run, group, d3, d5)
        training[group], validation[group], stats = _split_pool(group, stable)
        checks[group] = dict(candidates=len(assessed), **stats)
        audit.extend(assessed)
    full_train = _round_robin(*(training[group][:max(SIZES) // 2] for group in TRAIN_GROUPS))
    valid = _round_robin(*(validation[group] for group in TRAIN_GROUPS))
    train_seeds = {row["episode_seed"] for row in full_train}
    valid_seeds = {row["episode_seed"] for row in valid}
    all_rows = full_train + valid
    if (len(full_train) != max(SIZES) or len(valid) != 2 * VALIDATION_PER_GROUP or train_seeds & valid_seeds
            or len({d4(flatten(row["board"])) for row in all_rows}) != len(all_rows)):
        raise ValueError("Learnability subsets fail their planned counts or disjointness")
    files = {f"learn-train-{size}.jsonl": full_train[:size] for size in SIZES}
    files["learn-validation.jsonl"] = valid
    files["label-audit.jsonl"] = audit
    stats = {name: dict(rows=len(rows), group_counts=dict(Counter(row["learn_group"] for row in rows)),
                        source_episodes=len({row["episode_seed"] for row in rows}))
             for name, rows in files.items()}
    return files, dict(pools=checks, files=stats, disjoint_episode_seeds=True, disjoint_d4=True,
                       training_nested_prefix=True, validation_from_prior_training_archives=True)


def _manifest(target):
    path = target / "manifest.json"
    if not path.is_file():
        return None
    value = read_object(path)
    if (value["identity"] != identity({k: v for k, v in value.items() if k != "identity"})
            or value["implementation_sha256"] != digest(Path(__file__))):
        raise ValueError("Round 15 data manifest or implementation changed")
    for path, sha in value["inputs_sha256"].items():
        _pin({}, path, sha)
    for name, sha in value["files"].items():
        _pin({}, target / name, sha)
    return value


def prepare(out, teacher_run, onpolicy_run, restored_run, fresh_run):
    """Create or verify deterministic CPU-only data under the run's data folder."""
    out, teacher_run, onpolicy_run, restored_run, fresh_run = (
        Path(p).resolve() for p in (out, teacher_run, onpolicy_run, restored_run, fresh_run))
    if any(out.is_relative_to(source) or source.is_relative_to(out)
           for source in (teacher_run, onpolicy_run, restored_run, fresh_run)):
        raise ValueError("Round 15 needs a separate output folder")
    target = out / "data"
    target.mkdir(parents=True, exist_ok=True)
    with RunLock(target):
        prior = _manifest(target)
        if prior is not None:
            if prior["source_runs"] != list(map(str, (teacher_run, onpolicy_run, restored_run, fresh_run))):
                raise ValueError("Round 15 was prepared against different source runs")
            return prior
        return _prepare(target, teacher_run, onpolicy_run, restored_run, fresh_run)


def _prepare(target, teacher_run, onpolicy_run, restored_run, fresh_run):
    inputs = {}
    resource = read_object(_pin(inputs, restored_run / "resolved-config.json"))["config"]
    prep, dev = Path(resource["preparation"]), Path(resource["data"])
    plan = load_plan(prep)
    final = set(plan["seeds"]["final_test"])
    if len(final) != 500:
        raise ValueError("Expected the original 500 reserved final test seeds")
    for path in (prep / "plan.json", prep / "plan-lock.json", Path(plan["teacher_dir"]) / "manifest.json",
                 Path(plan["teacher_dir"]) / "teacher.dll"):
        _pin(inputs, path)
    teacher_train = _archived_board_table(teacher_run, "data/train.jsonl", inputs)
    onpolicy_train = _archived_board_table(onpolicy_run, "data/train.jsonl", inputs)
    protected = [teacher_train, onpolicy_train, _archived_board_table(teacher_run, "data/panel.jsonl", inputs),
                 _archived_board_table(restored_run, "data/train.jsonl", inputs), dev / "train.jsonl", dev / "dev.jsonl",
                 prep / "dataset-v1/train.jsonl", ROOT / "data/stock_scale/train.jsonl",
                 ROOT / "data/stock_scale/dev.jsonl", Path(resource["correction_data"]) / "train-2000.jsonl"]
    protected_boards = set()
    for path in protected:
        protected_boards.update(d4(flatten(row["board"])) for row in read(_pin(inputs, path)))
    teacher_rows, onpolicy_rows = read(teacher_train), read(onpolicy_train)
    if any(row["episode_seed"] in final for row in teacher_rows + onpolicy_rows):
        raise ValueError("A learnability source overlaps the final seed pool")
    panel, panel_stats = _select_panel(_panel_candidates(fresh_run, protected_boards, final, inputs))
    d3, d5 = Teacher(plan["teacher_dir"], 3), Teacher(plan["teacher_dir"], 5)
    _label_panel(panel, d3)
    files, stats = _learnability(teacher_run, onpolicy_run, teacher_rows, onpolicy_rows, d3, d5)
    files["panel.jsonl"] = panel
    for name, rows in files.items():
        path = target / name
        if path.is_file():
            canonical = [row if "d4_canonical" not in row else dict(row, d4_canonical=list(row["d4_canonical"]))
                         for row in rows]
            if read(path) != canonical:
                raise ValueError(f"Partially prepared Round 15 data changed: {path}")
        else:
            _atomic_jsonl(path, rows)
    report = dict(schema_version=1, status="completed", source_runs=list(map(str, (teacher_run, onpolicy_run,
                                                                                  restored_run, fresh_run))),
                  inputs_sha256=inputs, protected_d4_boards=len(protected_boards),
                  panel=dict(rows=len(panel), selection_uses_labels=False, **panel_stats),
                  learnability=stats, teacher_depths=[3, 5], teacher_dll_sha256=d3.manifest["dll_sha256"],
                  stability_rule="identical depth-3 and depth-5 best-action sets using the 1% near-tie rule",
                  retained_training_teacher_depth=3,
                  final_test_seed_list_sha256=identity(plan["seeds"]["final_test"]), final_test_seeds_used=0,
                  implementation_sha256=digest(Path(__file__)), files={name: digest(target / name) for name in files})
    report["identity"] = identity(report)
    lock_json(target / "manifest.json", report)
    return report

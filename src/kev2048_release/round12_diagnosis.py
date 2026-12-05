"""CPU teacher labels for Round 12, with the sealed Round 11 teacher-head control."""

from pathlib import Path
from statistics import mean

from . import round11_diagnosis as prior, round12_games as games
from .correction_data import _thresholds
from .data import digest, read
from .game import flatten
from .improve import lock_json
from .preparation import RunLock, identity, load_plan
from .prepared_data import _atomic_jsonl
from .staged_gameplay import canonical, read_object
from .teacher import Teacher


BUCKETS = ("all", "early", "middle", "late", "tile128", "crowded", "tile128_crowded")


def bucket(rows, tag):
    if tag == "all":
        return rows
    if tag in ("early", "middle", "late"):
        return [row for row in rows if row["stage"] == tag]
    return [row for row in rows if (tag == "crowded" or row["max_tile"] == 128)
            and (tag == "tile128" or row["empty_cells"] <= 2)]


def tally(rows, thresholds):
    result = prior._tally(rows)
    choices = [row for row in rows if row["choice"] and row["stage"] in thresholds]
    high = sum(row["high_cost"] and row["raw_gap"] >= thresholds[row["stage"]] for row in choices)
    result["dual"] = dict(choice_turns=len(choices), high_cost=high,
                          excluded_choice_turns=result["choice_turns"]-len(choices),
                          high_cost_rate=high/len(choices) if choices else None)
    return result


def arm_summary(rows, seeds, thresholds):
    per_seed = [dict(seed=seed, buckets={tag: tally(bucket([r for r in rows if r["seed"] == seed], tag), thresholds)
                                       for tag in BUCKETS}) for seed in seeds]
    summaries = {}
    for tag in BUCKETS:
        tallies = [game["buckets"][tag] for game in per_seed]
        summaries[tag] = prior._combined(tallies)
        dual = [item["dual"] for item in tallies]
        eligible = [item for item in dual if item["choice_turns"]]
        count = sum(item["choice_turns"] for item in dual)
        high = sum(item["high_cost"] for item in dual)
        summaries[tag]["dual"] = dict(choice_turns=count, high_cost=high, eligible_games=len(eligible),
            excluded_choice_turns=sum(item["excluded_choice_turns"] for item in dual),
            pooled_rate=high/count if count else None,
            game_mean_rate=mean(item["high_cost_rate"] for item in eligible) if eligible else None)
    return dict(games=len(seeds), per_seed=per_seed, buckets=summaries)


def comparison(left, right):
    if [r["seed"] for r in left["per_seed"]] != [r["seed"] for r in right["per_seed"]]:
        raise ValueError("Diagnostic comparison requires identical ordered seeds")
    result = {}
    for tag in BUCKETS:
        pairs = [(a["buckets"][tag], b["buckets"][tag])
                 for a, b in zip(left["per_seed"], right["per_seed"], strict=True)]
        metrics = {}
        for key in ("hit_rate", "high_cost_rate", "mean_normalized_cost", "dual_high_cost_rate"):
            selected = [(a["dual"], b["dual"]) for a, b in pairs] if key == "dual_high_cost_rate" else pairs
            selected = [(a, b) for a, b in selected if a["choice_turns"] and b["choice_turns"]]
            field = "high_cost_rate" if key == "dual_high_cost_rate" else key
            delta = mean(b[field]-a[field] for a, b in selected) if selected else None
            favorable = delta if key == "hit_rate" else -delta if delta is not None else None
            status = ("not_comparable" if delta is None else "tied" if abs(delta) <= 1e-12
                      else "improved" if favorable > 0 else "regressed")
            metrics[key] = dict(paired_eligible_games=len(selected), candidate_minus_reference=delta, assessment=status)
        result[tag] = metrics
    return dict(direction=games.ARM + " minus " + games.CONTROL, by_bucket=result,
                tie_absolute_tolerance=1e-12, interpretation="Descriptive own-rollout comparison; the two policies visit different boards.")


def diagnose(out, resolved):
    """Read completed gameplay, label only the new head, and seal a separate CPU report."""
    out = Path(out).resolve()
    if (resolved["identity"] != games._self_identity(resolved) or resolved["arm"] != games.ARM
            or resolved["game_seeds"] != games.SEEDS or read_object(out / "resolved-config.json") != resolved):
        raise ValueError("CPU diagnosis requires the locked Round 12 training identity")
    game_dir = out / "gameplay"
    locked = read_object(game_dir / "resolved-config.json")
    report = read_object(game_dir / "result.json")
    protocol = read_object(game_dir / "inference-plan.json")
    if (locked["identity"] != games._self_identity(locked) or locked["training_identity"] != resolved["identity"]
            or locked["candidates"] != [games.ARM] or locked["seeds"] != games.SEEDS
            or report.get("status") != "completed" or report["identity"] != locked["identity"]):
        raise ValueError("Only the complete thirty-game candidate can be diagnosed")
    _, _, reference_protocol, reference, files, _ = games.references(resolved)
    games.scale._validate_protocol(protocol, locked, reference_protocol)
    games.scale._started_seeds(game_dir, locked)
    candidate_rows = games.gameplay.collect_results(game_dir, locked)
    if report != canonical(games._report(game_dir, locked, reference, candidate_rows, protocol)):
        raise ValueError("Gameplay report differs from its fully replayed candidate and control")
    for path, sha in locked["inputs_sha256"].items():
        games.scale._pin(files, path, sha)
    for name in ("resolved-config.json", "result.json", "inference-plan.json"):
        games.scale._pin(files, game_dir / name)
    source = Path(resolved["reference_gameplay_run"])
    verification = read_object(source / "verification.json")
    old_report_path = source / "diagnosis/report-30.json"
    old_steps_path = source / "diagnosis/steps-30.jsonl"
    for path in (old_report_path, old_steps_path):
        games.scale._pin(files, path, verification["evidence_sha256"][path.relative_to(source).as_posix()])
    old_report = read_object(old_report_path)
    if (old_report["games_per_arm"] != 30 or old_report["teacher_depth"] != 3
            or old_report["steps_sha256"] != digest(old_steps_path)
            or old_report["analysis_code_sha256"] != digest(Path(prior.__file__))):
        raise ValueError("The original teacher scoring implementation or labels changed")
    prep = Path(resolved["config"]["preparation"])
    plan = load_plan(prep)
    teacher = Teacher(plan["teacher_dir"], 3)
    if teacher.manifest["dll_sha256"] != old_report["teacher_dll_sha256"]:
        raise ValueError("CPU comparison requires the same depth-three teacher DLL")
    master = Path(resolved["config"]["data"]) / "train.jsonl"
    manifest = read_object(master.parent / "manifest.json")
    games.scale._pin(files, master, manifest["files"]["train.jsonl"])
    thresholds = _thresholds(read(master))
    if thresholds != verification["teacher_cost_crosscheck"]["historical_cutoffs"]:
        raise ValueError("Historical absolute teacher-gap thresholds changed")
    for path in (master.parent / "manifest.json", prep / "plan.json", prep / "plan-lock.json",
                 Path(plan["teacher_dir"]) / "manifest.json", Path(plan["teacher_dir"]) / "teacher.dll"):
        games.scale._pin(files, path)
    for name in ("round12_diagnosis.py", "round12_games.py", "round11_diagnosis.py", "correction_data.py",
                 "teacher.py", "game.py", "gameplay_episode.py", "prepared_data.py", "preparation.py", "data.py"):
        games.scale._pin(files, Path(__file__).with_name(name))
    old_labels = [r for r in read(old_steps_path) if r["arm"] == games.CONTROL]
    previous = {(r["seed"], r["turn"]): r for r in old_labels}
    if len(previous) != len(old_labels):
        raise ValueError("Duplicated reused teacher-head labels")
    steps, cache = [], {}
    for root, seeds in ((Path(resolved["baseline_run"]), games.OLD_SEEDS), (source, games.NEW_SEEDS)):
        folder = root / "gameplay"
        batch = (folder, read_object(folder / "resolved-config.json"), read_object(folder / "result.json"))
        for seed in seeds:
            _, moves = prior._read_sequence(batch, games.CONTROL, seed, files)
            for move in moves:
                saved = previous.pop((seed, move["turn"]))
                board = flatten(move["before"])
                if cache.setdefault(board, saved["teacher_values"]) != saved["teacher_values"]:
                    raise ValueError("Conflicting reused scores for an exact oriented board")
                if saved != prior._step(games.CONTROL, seed, move, saved["teacher_values"]):
                    raise ValueError("Reused teacher label differs from its original trajectory")
                steps.append(saved)
    if previous:
        raise ValueError("Unmatched reused teacher labels")
    for seed in games.SEEDS:
        _, moves = prior._read_sequence((game_dir, locked, report), games.ARM, seed, files)
        for move in moves:
            board = flatten(move["before"])
            if board not in cache:
                cache[board] = teacher.values(board)
            steps.append(prior._step(games.ARM, seed, move, cache[board]))
    rule = dict(minimum_legal_actions=2, near_tie_fraction=.01, normalized_high_cost=.5,
                historical_raw_gap_thresholds=thresholds, dual_rule="normalized >= .5 AND raw_gap >= stage cutoff",
                dual_unavailable_stages=["late"], excluded_from_dual_denominator="forced steps and stages without a historical cutoff",
                max_tile_bucket="max tile exactly 128 before the action", crowded_bucket="at most two empty cells before the action")
    seal = dict(schema_version=1, training_identity=resolved["identity"], gameplay_identity=locked["identity"],
                teacher_depth=3, teacher_dll_sha256=teacher.manifest["dll_sha256"], rules=rule,
                seeds=games.SEEDS, source_sha256=files, final_test_seeds_used=0)
    seal["identity"] = identity(seal)
    target = out / "diagnosis"
    target.mkdir(exist_ok=True)
    with RunLock(target):
        existing = (target / "result.json").is_file()
        if existing and any(not (target / name).is_file() for name in ("manifest.json", "steps.jsonl")):
            raise ValueError("Completed diagnosis is missing sealed evidence")
        lock_json(target / "manifest.json", seal)
        step_path = target / "steps.jsonl"
        if step_path.exists():
            if read(step_path) != steps:
                raise ValueError("Persisted CPU labels changed")
        else:
            _atomic_jsonl(step_path, steps)
        cohorts = {}
        for name, seeds in (("initial_10", games.OLD_SEEDS), ("additional_20", games.NEW_SEEDS), ("all_30", games.SEEDS)):
            arms = {arm: arm_summary([row for row in steps if row["arm"] == arm and row["seed"] in seeds], seeds, thresholds)
                    for arm in (games.CONTROL, games.ARM)}
            cohorts[name] = dict(arms=arms, paired=comparison(arms[games.CONTROL], arms[games.ARM]))
        for tag in prior.BUCKETS:
            current = cohorts["all_30"]["arms"][games.CONTROL]["buckets"][tag]
            if {key: value for key, value in current.items() if key != "dual"} != old_report["arms"][games.CONTROL]["buckets"][tag]:
                raise ValueError("Reused control aggregate differs from the original diagnostic report")
        result = dict(status="completed", identity=seal["identity"], gameplay_identity=locked["identity"],
                      candidate_id=games.ARM, reference_id=games.CONTROL, cohorts=cohorts, rules=rule,
                      reference_steps_reused=len(old_labels), candidate_steps_scored=len(steps)-len(old_labels),
                      exact_oriented_boards=len(cache), steps_sha256=digest(step_path), final_test_seeds_used=0,
                      weighting="Primary rates average within each eligible game, then weight games equally. Pooled rates and all choice/game denominators are also reported.")
        if any(digest(path) != sha for path, sha in files.items()):
            raise ValueError("Diagnostic source changed during CPU scoring")
        lock_json(target / "result.json", result)
        return result

"""Train a nested 1k–8k head ladder and measure paired development-game growth."""

import gc
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, improve
from .data import digest, read
from .preparation import Budget, RunLock, identity, load_plan
from .round6_order import artifacts
from .round6_selection import incumbent
from .round7_growth import B18, GATES, SIZES, arm_id, growth_report, ordered_prefix


PATHS = ("preparation", "data", "base", "checkpoint", "feature_cache", "cache_run", "head_reference",
         "reference_run", "correction_data", "b18_run")


def load_config(path):
    config = improve.read_json(Path(path))
    if (not isinstance(config, dict) or set(config) != {*PATHS, "schema_version", "device", "threads", "sizes"}
            or type(config["schema_version"]) is not int or config["schema_version"] != 1
            or config["device"] != "cuda" or type(config["threads"]) is not int or config["threads"] < 1
            or config["sizes"] != list(SIZES)):
        raise ValueError("Expected the fixed five-size CUDA scale experiment configuration")
    for key in PATHS:
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"Missing scale experiment path: {key}")
        config[key] = str(Path(config[key]).resolve())
    return config


def references(config, seeds):
    old = Path(config["reference_run"])
    sealed = improve.read_json(old / "completed-resume-before.json")
    if not sealed or any(digest(old / name) != sha for name, sha in sealed.items()):
        raise ValueError("Original development episode evidence changed")
    original = improve.read_json(old / "result.json")
    b18_dir = Path(config["b18_run"])
    b18 = improve.read_json(b18_dir / "result.json")
    b18_games = improve.read_json(b18_dir / "gameplay" / "result.json")
    if (original["status"] != "completed" or original["final_test_seeds_used"] != 0
            or b18["status"] != "completed" or b18["final_test_seeds_used"] != 0
            or b18["gameplay"] != b18_games or b18_games["stage"] != "screened_out_30"):
        raise ValueError("Expected the original three completed reference arms and the 30-game B18 screen")
    arms = {**original["results"], B18: b18_games["results"][B18]}
    for name, rows in arms.items():
        ordered_prefix(rows, seeds)
        if len(rows) != (30 if name == B18 else 100):
            raise ValueError("Source development game counts changed")
    return arms


def resolve(config, out):
    from . import round7_data

    resolved, snapshot, original, cache, predictions, _ = improve.resolve_inputs(config)
    dataset = out / "data"
    args = (dataset, Path(config["preparation"]), Path(config["data"]), Path(config["correction_data"]))
    manifest = (round7_data.verify if (dataset / "manifest.json").is_file() else round7_data.prepare)(*args)
    largest = None
    # Reading the actual five files checks that fitting a prefix really uses the published boards in order.
    for n in reversed(SIZES):
        entry = manifest["datasets"][str(n)]
        path = Path(entry["train_file"]).resolve()
        if not path.is_relative_to(dataset) or digest(path) != entry["train_sha256"]:
            raise ValueError(f"Training data seal changed for {n} boards")
        train = read(path)
        if len(train) != n or (largest is not None and train != largest[:n]):
            raise ValueError("Training sets must be exact ordered prefixes across sizes")
        if largest is None:
            largest = train
    plan = load_plan(Path(config["preparation"]))
    seeds, final = plan["seeds"]["gameplay_dev"], plan["seeds"]["final_test"]
    if len(set(final)) != 500 or set(seeds).intersection(final):
        raise ValueError("Development and final seeds must be disjoint")
    base_games = references(config, seeds)
    for path in (dataset / "manifest.json", Path(config["reference_run"]) / "completed-resume-before.json",
                 Path(config["correction_data"]) / "result.json", Path(config["b18_run"]) / "result.json",
                 Path(config["b18_run"]) / "gameplay" / "result.json"):
        resolved["references"][str(path)] = digest(path)
    for size in SIZES:
        item = manifest["datasets"][str(size)]
        for key in ("train", "index"):
            resolved["references"][str(Path(item[key + "_file"]).resolve())] = item[key + "_sha256"]
    cache_root = Path(config["feature_cache"])
    for split in ("train", "dev"):
        for shard in cache[split]["chunks"]:
            path = Path(shard["path"]).resolve()
            if not path.is_relative_to(cache_root) or digest(path) != shard["file_sha256"]:
                raise ValueError(f"Shared official feature shard differs from the archived descriptor: {path}")
            resolved["references"][str(path)] = shard["file_sha256"]
    for name in ("round7_scale.py", "round7_growth.py", "round7_data.py", "round7_fit.py",
                 "round6_order.py", "round6_selection.py", "correction_fit.py", "gameplay_metrics.py"):
        resolved["implementation_sha256"][name] = digest(Path(__file__).with_name(name))
    resolved.pop("diagnostic_indices_sha256")
    del resolved["identity"]
    resolved.update(nested_sizes=list(SIZES), evaluation_gates=GATES, primary_tile=256,
                    all_sizes_receive_fixed_first_10=True, final_test_seeds_used=0)
    resolved["identity"] = identity(resolved)
    return resolved, snapshot, original, cache, predictions, largest, base_games, seeds


def selection_report(base_games, games, growth):
    full = []
    for n in SIZES:
        key = arm_id(n)
        rows = games["results"][key]
        if len(rows) == 100:
            full.append((key, dict(candidate_games=100, stage="full_100", results={key: rows})))
    official_ranking = incumbent({key: rows for key, rows in base_games.items() if key != B18}, full)
    return dict(target_tile_256_sizes=growth["sizes_meeting_100_game_target"],
                original_large_tile_development_ranking=official_ranking)


def training_artifacts(out):
    paths = [out / "resolved-config.json", out / "gameplay-candidates.json"]
    for directory in ("features", "arms"):
        paths.extend(p for p in (out / directory).rglob("*") if p.is_file()
                     and p.name not in {"progress.jsonl", "status.json", "run.lock"} and p.suffix != ".tmp"
                     and "incomplete" not in p.relative_to(out).parts)
    return {p.relative_to(out).as_posix(): digest(p) for p in sorted(paths)}


def train(out, config, resolved, snapshot, rows, cache, largest, predictions, events, deadline, completed):
    import torch
    from . import round7_fit
    from .improve_fit import screen_metrics
    from .staged_gameplay import canonical

    seal = out / "training-result.json"
    saved = improve.read_json(seal)
    if saved:
        if (saved["identity"] != resolved["identity"] or saved["artifacts"] != training_artifacts(out)
                or [item["train_rows"] for item in saved["candidates"]] != list(SIZES)):
            raise ValueError("The five trained arms or their common input evidence changed")
        return saved
    if completed:
        raise ValueError("A completed scale run is missing the five trained heads")
    dev = rows["dev"]
    reference = screen_metrics(dev, predictions["2k-kl015"])
    prepared = round7_fit.prepare_features(config, out / "features", rows["train"], dev, largest, events, deadline,
                                           resolved=resolved, snapshot=snapshot, cache=cache)
    trials, candidates = {}, []
    for n in SIZES:
        experiment.check_budget(deadline)
        name = arm_id(n)
        folder = out / "arms" / name
        fitted = round7_fit.fit_arm(folder, config, resolved, prepared, largest[:n], dev, events, deadline)
        stored = improve.read_json(folder / "result.json")
        if canonical(fitted) != stored or stored["train_rows"] != n or stored["dev_rows"] != 2000:
            raise ValueError(f"Scale arm {name} did not publish the expected matched training run")
        candidate = improve.candidate_record(name, folder / "checkpoint", folder / "dev-predictions.json", "head",
                                             stored["best_epoch"], folder / "result.json", dev, reference)
        if (candidate["checkpoint_files"] != stored["checkpoint_files"]
                or candidate["screen"]["R"] != stored["screen"]["R"]
                or stored["reload_cached_dev"]["rows"] != len(dev)
                or stored["reload_official_native"]["rows"] != 32
                or any(stored["dev_buckets"][str(tile)]["n"] != sum(r["max_tile"] == tile for r in dev)
                       for tile in (64, 128))):
            raise ValueError(f"Scale arm {name} checkpoint, fixed-board screen or probe evidence changed")
        candidate["original_large_tile_board_gate"] = dict(passed=candidate.pop("eligible"),
                                                           conditions=candidate.pop("conditions"))
        candidate.update(id=name, train_rows=n, gameplay_admission="common_first_ten_development_seeds")
        trials[name] = dict(train_rows=n, training_episodes=len({row["episode_id"] for row in largest[:n]}),
                            result_file=str(folder / "result.json"),
                            result_sha256=candidate["trial_result_sha256"], best_epoch=stored["best_epoch"],
                            screen=candidate["screen"])
        candidates.append(candidate)
    del prepared
    gc.collect()
    torch.cuda.empty_cache()
    improve.lock_json(out / "gameplay-candidates.json", dict(identity=resolved["identity"], candidates=candidates,
                                                            final_test_seeds_used=0))
    training = dict(identity=resolved["identity"], trials=trials, candidates=candidates, artifacts=training_artifacts(out))
    improve.lock_json(seal, training)
    events.emit("scale_training_completed", sizes=list(SIZES), development_boards=2000)
    return training


def run(config_path, out, resume=False):
    from . import native

    config = load_config(config_path)
    out = Path(out).resolve()
    if any(out.is_relative_to(Path(config[key])) or Path(config[key]).is_relative_to(out) for key in PATHS):
        raise ValueError("Use a scale output directory separate from the source runs and model files")
    if not out.exists() and not resume:
        out.mkdir(parents=True)
    if not out.is_dir() or (not resume and any(p.name != "data" for p in out.iterdir())):
        raise ValueError("Use a fresh scale run, a data-only prepared folder, or --resume for an existing run")
    if resume and not (out / "scale-plan.json").is_file():
        raise ValueError("Resume requires a previously initialized scale experiment")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out), Budget(Path(config["preparation"]), "round7-scale:" + identity(str(out))[:12], 16*3600) as budget:
        improve.lock_json(out / "scale-plan.json", dict(config=config, gates=GATES, primary_tile=256,
                                                       all_sizes_receive_fixed_first_10=True))
        events = experiment.Events(out)
        previous = improve.read_json(out / "result.json")
        try:
            if previous and previous["artifacts"] != artifacts(out):
                raise ValueError("Completed scale experiment evidence changed")
            if not previous:
                events.emit("scale_inputs")
            resolved, snapshot, rows, cache, predictions, largest, base_games, seeds = resolve(config, out)
            improve.lock_json(out / "resolved-config.json", resolved)
            experiment.check_budget(budget.deadline)
            if not previous:
                native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
            training = train(out, config, resolved, snapshot, rows, cache, largest, predictions,
                             events, budget.deadline, previous is not None)
            del rows, largest, predictions
            gc.collect()

            from . import round7_games

            game_dir = out / "gameplay"
            if previous and not (game_dir / "result.json").is_file():
                raise ValueError("Completed scale experiment has no complete gameplay evidence")
            games = round7_games.run(config, out, training["candidates"], game_dir, budget.deadline,
                                     resume=game_dir.is_dir())
            if games["status"] != "completed":
                raise experiment.ExperimentBudgetStop(games.get("reason", "Scale development games remain incomplete"))
            if games["final_test_seeds_used"] != 0:
                raise ValueError("Scale evaluation must only use development seeds")
            growth = growth_report(games["results"], base_games, seeds)
            improve.lock_json(out / "growth.json", growth)
            selection = selection_report(base_games, games, growth)
            improve.check_inputs_unchanged(resolved, snapshot)
            report = dict(status="completed", identity=resolved["identity"], sizes=list(SIZES),
                          candidate_games=sum(len(games["results"][arm_id(n)]) for n in SIZES),
                          training=training, selection=selection, final_test_seeds_used=0, artifacts=artifacts(out))
            improve.lock_json(out / "result.json", report)
            if not previous:
                events.emit("completed", status="completed", candidate_games=report["candidate_games"],
                            passing_256=selection["target_tile_256_sizes"])
            return report
        except experiment.ExperimentBudgetStop as error:
            if not previous:
                events.emit("budget_stop", status="stopped", reason=str(error))
            return dict(status="budget_stopped", reason=str(error), final_test_seeds_used=0)
        except BaseException as error:
            if not previous:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:400])
            raise

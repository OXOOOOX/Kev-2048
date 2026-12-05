"""One matched head experiment using boards collected from the current Kev policy."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, gameplay, gameplay_completed
from .data import digest, read, write
from .improve import candidate_record, check_inputs_unchanged, lock_json, read_json
from .preparation import ROOT, Budget, RunLock, identity, load_plan
from .prepared_data import verify_dataset


PATHS = ("preparation", "data", "base", "checkpoint", "feature_cache", "cache_run", "reference_run")
TRIAL = "lr8e-5-kl015"
CANDIDATE = "head2000-current-kev"


def load_config(path):
    config = read_json(Path(path))
    fields = {"schema_version", "device", "threads", "training_seed_start", "training_seed_count", *PATHS}
    if not isinstance(config, dict) or set(config) != fields or config["schema_version"] != 1 or config["device"] != "cuda":
        raise ValueError("Expected current-policy correction schema v1 with explicit CUDA")
    for name in PATHS:
        if not isinstance(config[name], str) or not config[name]:
            raise ValueError(f"Missing local input path: {name}")
        config[name] = str(Path(config[name]).resolve())
    for name in ("threads", "training_seed_start", "training_seed_count"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"Expected a positive integer: {name}")
    if config["training_seed_count"] > 48:
        raise ValueError("The correction pilot supports at most 48 collection seeds")
    return config


def collection_seeds(config, plan):
    start = config["training_seed_start"]
    seeds = list(range(start, start + config["training_seed_count"]))
    historical = {row["episode_seed"] for part in ("train", "dev")
                  for row in read(ROOT / "data" / "stock_scale" / (part + ".jsonl"))}
    reserved = {seed for group in plan["seeds"].values() for seed in group}
    if reserved.union(historical).intersection(seeds):
        raise ValueError("Current-policy collection seeds overlap the sealed plan or historical fixtures")
    return seeds


def resolve_inputs(config):
    preparation, data, source = (Path(config[key]) for key in ("preparation", "data", "reference_run"))
    plan = load_plan(preparation)
    seeds = collection_seeds(config, plan)
    reference_config = read_json(source / "resolved-config.json")["config"]
    expected = {key: config[key] for key in ("preparation", "base", "device", "threads")}
    expected["official"] = config["checkpoint"]
    if any(reference_config[key] != value for key, value in expected.items()):
        raise ValueError("The existing gameplay reference uses different model inputs or settings")
    old, checkpoints, snapshot = gameplay.resolve_inputs(reference_config, source, resume=True)
    reference_result = read_json(source / "result.json")
    protocol = read_json(source / "inference-plan.json")
    if reference_result.get("status") != "completed" or protocol["mode"] != "official_prefix_single":
        raise ValueError("Expected the completed original official-prefix comparison")
    reference_games = gameplay.collect_results(source, old)
    gameplay_completed.validate(source, old, protocol, reference_games, reference_result)
    if reference_result["summary"]["ranking"][0] != TRIAL:
        raise ValueError("The fixed collection checkpoint is not the selected 2k head")
    champion = checkpoints[TRIAL]

    data_manifest = read_json(data / "manifest.json")
    data_files = data_manifest["files"]
    data_sha = digest(data / "manifest.json")
    if data_manifest["status"] != "ready" or not verify_dataset(data, preparation)["passed"]:
        raise ValueError("Expected the unchanged, verified original board dataset")
    master, baseline, dev = (read(data / file) for file in ("train.jsonl", "train-2000.jsonl", "dev.jsonl"))
    if (len(master), len(baseline), len(dev)) != (8000, 2000, 2000):
        raise ValueError("Unexpected source train and development board counts")
    experiment.subset_indices(master, baseline)
    files = {**old["frozen_files"], "checkpoint/head.pt": old["checkpoint_files"]["official"]["head.pt"]}
    references = {}
    for label, directory, size in (("2k", Path(reference_config["experiment"]), 2000),
                                   ("8k", Path(config["cache_run"]), 8000)):
        training = read_json(directory / "resolved-config.json")
        result = read_json(directory / "result.json")
        if (training["identity"] != identity({k: v for k, v in training.items() if k != "identity"})
                or result["identity"] != training["identity"] or result["status"] != "completed"
                or result["train_rows"] != size or result["dev_rows"] != 2000
                or training["data_manifest_sha256"] != data_sha or training["data_files"] != data_files
                or training["files"] != files or training["runtime"] != old["runtime"]
                or training["preparation_plan_sha256"] != old["plan_sha256"]
                or training["config"]["feature_cache"] != config["feature_cache"]):
            raise ValueError(f"The {label} training reference does not match the original data and encoder")
        trial = experiment.completed_trial(directory / TRIAL, training["identity"])
        if trial is None or [t for t in result["trials"] if t["trial"] == TRIAL] != [trial]:
            raise ValueError(f"Missing verified {label} reference head")
        for file in (directory / "resolved-config.json", directory / "result.json",
                     directory / TRIAL / "result.json", directory / TRIAL / "dev-predictions.json"):
            references[str(file)] = digest(file)
        if label == "8k":
            cache_path = directory / "feature-cache.json"
            if read_json(cache_path) != result["feature_cache"]:
                raise ValueError("The existing FP32 feature cache descriptor changed")
            references[str(cache_path)] = digest(cache_path)
    for name in ("resolved-config.json", "inference-plan.json", "result.json"):
        references[str(source / name)] = digest(source / name)
    for name, sha in old["checkpoint_files"][TRIAL].items():
        references[str(champion / name)] = sha
    code = ("correction.py", "correction_data.py", "correction_fit.py", "improve.py", "improve_fit.py",
            "experiment.py", "head_fit.py", "native.py", "game.py", "gameplay.py", "feature_cache.py",
            "preparation.py", "prepared_data.py", "teacher.py")
    resolved = dict(schema_version=1, config=config, files=files, runtime=old["runtime"],
                    implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in code},
                    preparation_plan_sha256=old["plan_sha256"], data_manifest_sha256=data_sha,
                    data_files=data_files, references=references, source_gameplay_identity=old["identity"],
                    champion=str(champion), champion_trial=TRIAL, collection_seeds=seeds,
                    final_test_seeds_used=0, final_seed_list_sha256=identity(plan["seeds"]["final_test"]))
    resolved["identity"] = identity(resolved)
    return resolved, snapshot, champion, master, baseline, dev


def read_training_data(data_dir, data_report):
    path = Path(data_report["train_file"]).resolve()
    if path != data_dir / "train-2000.jsonl":
        raise ValueError("Correction report points outside the expected 2k training file")
    rows = read(path)
    if len(rows) != 2000:
        raise ValueError("The correction dataset must remain the same training size as the reference")
    return rows, {"result_sha256": digest(data_dir / "result.json"), "train_2000_sha256": digest(path)}


def board_selection(out, resolved, dev, fit_result):
    from .improve_fit import screen_metrics

    source = Path(resolved["config"]["reference_run"])
    previous = Path(read_json(source / "resolved-config.json")["config"]["experiment"]) / TRIAL
    reference = screen_metrics(dev, read_json(previous / "dev-predictions.json"))
    trial = out / TRIAL
    item = candidate_record(TRIAL, trial / "checkpoint", trial / "dev-predictions.json", "head",
                            fit_result["best_epoch"], trial / "result.json", dev, reference)
    item["id"] = CANDIDATE
    if item["checkpoint_files"] != fit_result["checkpoint_files"]:
        raise ValueError("Published checkpoint no longer matches the training result")
    if not item["best_epoch"]:
        item.update(eligible=False, reason="unchanged_head")
    return dict(identity=resolved["identity"], reference=reference, candidates=[item],
                candidate=item if item["eligible"] else None, final_test_seeds_used=0)


def evaluate(config, out, candidate, deadline):
    from . import improve_gameplay

    path = out / "gameplay"
    return improve_gameplay.run(config, out, candidate, path, deadline, resume=path.is_dir(), quick=True)


def finish(out, resolved, snapshot, data_report, fit_result=None, selection=None, games=None):
    check_inputs_unchanged(resolved, snapshot)
    stage = (games["stage"] if games else "no_board_candidate" if fit_result else "insufficient_training_boards")
    artifacts = ["resolved-config.json", str(Path("training-data") / "result.json")]
    if fit_result:
        artifacts += ["dataset-seal.json", str(Path(TRIAL) / "result.json"), "selection.json"]
    if games:
        artifacts.append(str(Path("gameplay") / "result.json"))
    # Separate collection games, which generated training boards, from games used for model selection.
    report = dict(status="completed", stage=stage, identity=resolved["identity"], data=data_report,
                  trial=fit_result, selection=selection, gameplay=games,
                  candidate_games=games["candidate_games"] if games else 0, final_test_seeds_used=0,
                  artifacts={name: digest(out / name) for name in artifacts})
    lock_json(out / "result.json", report)
    return report


def execute(config, out, resolved, snapshot, champion, master, baseline, dev, events, deadline, completed):
    from . import correction_data

    data_dir = out / "training-data"
    seeds = resolved["collection_seeds"]
    if completed:
        data_report = correction_data.verify(data_dir, config, champion, seeds, master, baseline, dev)
    else:
        from . import native

        native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
        data_report = correction_data.run(data_dir, config, champion, seeds, master, baseline, dev, events, deadline)
    if data_report["status"] == "budget_stopped":
        raise experiment.ExperimentBudgetStop("Training collection reached the computation budget")
    if data_report["status"] == "insufficient":
        return finish(out, resolved, snapshot, data_report)
    if data_report["status"] != "completed":
        raise ValueError("Unexpected correction data status")
    train, dataset_seal = read_training_data(data_dir, data_report)
    lock_json(out / "dataset-seal.json", dataset_seal)
    trial = out / TRIAL
    if completed:
        fit_result = experiment.completed_trial(trial, resolved["identity"])
        if fit_result is None:
            raise ValueError("Completed correction experiment is missing its training result")
    else:
        from . import correction_fit

        fit_result = correction_fit.run(trial, config, resolved, snapshot, master, train, dev, events, deadline)
    selection = board_selection(out, resolved, dev, fit_result)
    lock_json(out / "selection.json", selection)
    if not completed:
        board = selection["candidates"][0]
        events.emit("board_screening", R=board["screen"]["R"], reference_R=selection["reference"]["R"],
                    qualified=board["eligible"], conditions=board["conditions"])
    games = None
    if selection["candidate"]:
        if completed and not (out / "gameplay" / "result.json").is_file():
            raise ValueError("Completed correction experiment is missing its gameplay evidence")
        games = evaluate(config, out, selection["candidate"], deadline)
        if games["status"] != "completed":
            raise experiment.ExperimentBudgetStop(games.get("reason", "Development games remain incomplete"))
    return finish(out, resolved, snapshot, data_report, fit_result, selection, games)


def run(config_path, out, resume=False):
    config = load_config(config_path)
    out = Path(out).resolve()
    if resume:
        if not (out / "resolved-config.json").is_file():
            raise ValueError("--resume requires an initialized correction experiment")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    phase = "correction:" + identity(str(out))[:12]
    with RunLock(out), Budget(Path(config["preparation"]), phase, 16 * 3600) as budget:
        events = experiment.Events(out)
        previous = read_json(out / "result.json")
        completed = previous is not None and previous["status"] == "completed"
        try:
            if completed:
                for relative, sha in previous["artifacts"].items():
                    path = (out / relative).resolve()
                    if not path.is_relative_to(out) or digest(path) != sha:
                        raise ValueError(f"Completed experiment evidence changed: {relative}")
            else:
                events.emit("verify_data")
            resolved, snapshot, champion, master, baseline, dev = resolve_inputs(config)
            lock_json(out / "resolved-config.json", resolved)
            experiment.check_budget(budget.deadline)
            result = execute(config, out, resolved, snapshot, champion, master, baseline, dev,
                             events, budget.deadline, completed)
            if not completed:
                events.emit("completed", status="completed", stage=result["stage"], games=result["candidate_games"])
            return result
        except experiment.ExperimentBudgetStop as error:
            if not completed:
                events.emit("budget_stop", status="stopped")
            return dict(status="verification_budget_stopped" if completed else "budget_stopped",
                        reason=str(error), resume_required=True, final_test_seeds_used=0)
        except BaseException as error:
            if not completed:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise

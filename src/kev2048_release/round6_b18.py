"""Export the locked B epoch 18 head and run its development diagnostic."""

import argparse
import copy
import inspect
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, feature_cache, improve, improve_gameplay
from .assets import FILES
from .data import digest, read, write
from .game import flatten, legal
from .preparation import Budget, RunLock, identity, runtime_identity


PATHS = ("preparation", "data", "base", "checkpoint", "feature_cache", "cache_run",
         "reference_run", "control_run", "improvement_run")
TRIAL = "b-stage-weight"
EPOCH = 18
CANDIDATE = "head8000-b18"
SOURCE_STATE = "states/ae54888df1d44fcfad54d7ecd4901c10.pt"
SOURCE_SHA = "b2146fe5700491907edd974363cfc438f56bda417c091d1545f250f9233bb460"
CONTROL_TRIAL = "lr8e-5-kl015"
PROBE_COUNT = 32
BOARD_ROWS = 2000
EXPECTED_SCREEN = (.227622, .242394, .265510, .63875)


def load_config(path):
    config = improve.read_json(Path(path))
    fields = {*PATHS, "schema_version", "threads", "device"}
    if (not isinstance(config, dict) or set(config) != fields
            or type(config["schema_version"]) is not int or config["schema_version"] != 1
            or config["device"] != "cuda"
            or type(config["threads"]) is not int or config["threads"] < 1):
        raise ValueError("Expected round 6 schema v1 with explicit CUDA and a positive thread count")
    for name in PATHS:
        if not isinstance(config[name], str) or not config[name]:
            raise ValueError(f"Missing local path: {name}")
        config[name] = str(Path(config[name]).resolve())
    return config


def _locked_run(path):
    source = improve.read_json(path)
    if not source or source.get("identity") != identity({k: v for k, v in source.items() if k != "identity"}):
        raise ValueError(f"Source run identity differs: {path}")
    return source


def _dev_shards(cache, root):
    if cache["split"] != "dev" or cache["rows"] != BOARD_ROWS:
        raise ValueError("The fixed development cache must contain 2,000 rows")
    master_key = cache["master_key"]
    offset = 0
    for chunk in cache["chunks"]:
        path = Path(chunk["path"]).resolve()
        expected = root / master_key / f"dev-{offset:05d}.features"
        count = min(512, BOARD_ROWS - offset)
        key = identity(dict(master=master_key, split="dev", offset=offset, count=count, format=1))
        if (count <= 0 or path != expected or not path.is_relative_to(root)
                or chunk["offset"] != offset or chunk["rows"] != count or chunk["key"] != key
                or digest(path) != chunk["file_sha256"]):
            raise ValueError(f"Fixed development feature shard differs: {path}")
        offset += count
    if offset != BOARD_ROWS:
        raise ValueError("The fixed development cache does not cover every row")
    return cache["chunks"]


def resolve_inputs(config):
    improvement = Path(config["improvement_run"])
    source = _locked_run(improvement / "resolved-config.json")
    control = Path(config["control_run"])
    old_control = _locked_run(control / "resolved-config.json")
    shared = ("data", "preparation", "base", "checkpoint", "cache_run", "reference_run", "device", "threads")
    if (any(source["config"][key] != config[key] for key in shared)
            or source["config"]["head_reference"] != config["control_run"]
            or old_control["runtime"] != source["runtime"] or runtime_identity() != source["runtime"]
            or old_control["data_files"] != source["data_files"]
            or old_control["files"] != source["files"]):
        raise ValueError("The B trial and 2k control must use the sealed development data and frozen encoder")
    snapshot, files = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    files["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    if files != source["files"]:
        raise ValueError("The original backbone, adapter, tokenizer or initial head changed")

    trial = improvement / TRIAL
    trial_report = experiment.completed_trial(trial, source["identity"])
    if trial_report is None or trial_report["completed_epochs"] < EPOCH:
        raise ValueError("Expected the completed B training trial and its epoch history")
    state_path = trial / SOURCE_STATE
    if digest(state_path) != SOURCE_SHA:
        raise ValueError("The exact B epoch 18 source state failed its pinned SHA-256")

    dev_path = Path(config["data"]) / "dev.jsonl"
    dev = read(dev_path)
    if len(dev) != BOARD_ROWS or any(row["valid_moves"] != legal(flatten(row["board"])) for row in dev):
        raise ValueError("Expected the fixed 2,000 development boards with their original legal options")
    cache_path = Path(config["cache_run"]) / "feature-cache.json"
    reference_path = control / CONTROL_TRIAL / "dev-predictions.json"
    references = {str(path): digest(path) for path in (cache_path, reference_path)}
    if any(source["references"].get(path) != sha for path, sha in references.items()):
        raise ValueError("Original feature cache descriptor or control predictions changed")
    cache = improve.read_json(cache_path)["dev"]
    references.update({chunk["path"]: chunk["file_sha256"]
                       for chunk in _dev_shards(cache, Path(config["feature_cache"]))})
    references.update({str(path): digest(path) for path in
                       (improvement / "resolved-config.json", control / "resolved-config.json",
                        trial / "result.json", trial / "history.json", state_path)})
    code = dict(source["implementation_sha256"])
    code[Path(__file__).name] = digest(Path(__file__))
    resolved = dict(schema_version=1, phase=CANDIDATE, config=config, runtime=source["runtime"],
                    source_run_identity=source["identity"], source_trial=TRIAL, source_epoch=EPOCH,
                    source_state=str(state_path), source_state_sha256=SOURCE_SHA, files=files,
                    data_files=source["data_files"], data_manifest_sha256=source["data_manifest_sha256"],
                    preparation_plan_sha256=source["preparation_plan_sha256"], references=references,
                    implementation_sha256=code, final_test_seeds_used=0,
                    final_seed_list_sha256=source["final_seed_list_sha256"])
    resolved["identity"] = identity(resolved)
    improve.check_inputs_unchanged(resolved, snapshot)
    return resolved, snapshot, dev, cache, reference_path


def _source_head(resolved):
    import torch

    state_path = Path(resolved["source_state"])
    state = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
    fit = state["state"]
    history = improve.read_json(state_path.parent.parent / "history.json")
    if (state["identity"] != resolved["source_run_identity"] or fit["next_epoch"] != EPOCH + 1
            or fit["history"] != history[:EPOCH + 1] or fit["history"][-1]["epoch"] != EPOCH):
        raise ValueError("Source state is not the exact completed B epoch 18")
    head = fit["head_state"]
    if not head or any(tensor.dtype != torch.float32 or not torch.isfinite(tensor).all() for tensor in head.values()):
        raise ValueError("B epoch 18 head parameters must be finite FP32 tensors")
    return head


def _cached_predictions(head, dev, features):
    import torch

    with torch.inference_mode():
        predictions = []
        for row, (q, k) in zip(dev, features, strict=True):
            probabilities = head(q, k).softmax(-1).cpu()
            pick = row["valid_moves"][int(probabilities.argmax())]
            predictions.append(dict(predicted=pick, probabilities=probabilities.tolist()))
    return predictions


def _export(out, resolved, dev, cache, events, deadline):
    import torch
    from kev.checkpoint import Checkpoint
    from . import native

    config = resolved["config"]
    source = _source_head(resolved)
    metadata = Checkpoint(config["checkpoint"]).meta
    events.emit("checkpoint_export", epoch=EPOCH, source_sha256=SOURCE_SHA)
    checkpoint = experiment.save_best_checkpoint(
        out, {**config, "mode": "round6_b18_research"}, metadata, source, resolved["identity"], EPOCH)
    checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    if any(checkpoint_files[name] != resolved["files"][f"checkpoint/{name}"] for name in FILES):
        raise ValueError("B18 export changed the frozen adapter or tokenizer")
    experiment.check_budget(deadline)
    tok, model, meta = native.local_model(Path(config["base"]), checkpoint, config["device"])
    reloaded = model.head.state_dict()
    if (any(parameter.requires_grad for parameter in model.parameters()) or model.head.temperature != 1.0
            or source.keys() != reloaded.keys()
            or any(t.dtype != torch.float32 or not torch.equal(t.cpu(), source[name]) for name, t in reloaded.items())):
        raise ValueError("The native reload must use the exact B18 FP32 head at temperature 1")

    encoder = native._encoding_identity(tok, model, meta, config["device"])
    encoder["experiment_extraction"] = dict(mode="official_probs_head_inputs", batch_size=1,
                                             source=inspect.getsource(experiment.official_features))
    if encoder != cache["encoder"]:
        raise ValueError("Native runtime does not match the fixed development cache")
    features = []
    for chunk in cache["chunks"]:
        experiment.check_budget(deadline)
        offset, count = chunk["offset"], chunk["rows"]
        batch = dev[offset:offset + count]
        values, error = feature_cache.read_features(Path(chunk["path"]), chunk["key"],
            [len(row["valid_moves"]) for row in batch], model.lm.config.hidden_size, config["device"])
        if error:
            raise ValueError(f"Cannot read the fixed development features: {error}")
        features.extend(values)

    source_head = copy.deepcopy(model.head)
    source_head.load_state_dict(source)
    expected = _cached_predictions(source_head, dev, features)
    predictions = _cached_predictions(model.head, dev, features)
    cached_check = experiment.assert_prediction_parity(expected, predictions)
    indices = experiment.stratified_indices(dev, PROBE_COUNT)
    experiment.check_budget(deadline)
    native_check = native.parity(tok, model, [dev[i] for i in indices], [features[i] for i in indices])
    native_check.update(argmax_equal=True, indices=indices)
    write(out / "dev-predictions.json", predictions)
    report = dict(status="completed", identity=resolved["identity"], source_state_sha256=SOURCE_SHA,
                  checkpoint_files=checkpoint_files, predictions_sha256=digest(out / "dev-predictions.json"),
                  reload_cached_dev=cached_check, reload_official_native=native_check,
                  cached_dev_rows=len(features), cached_dev_shards=len(cache["chunks"]))
    improve.lock_json(out / "export.json", report)
    events.emit("checkpoint_verified", epoch=EPOCH, cached_rows=len(features),
                native_rows=native_check["rows"], max_probability_error=native_check["max_abs_probability_error"])
    return report


def _require_b18_screen(candidate):
    screen = candidate["screen"]
    stage = screen["stages"]
    actual = screen["R"], stage["early"]["mean_cost"], stage["middle"]["mean_cost"], stage["late"]["best_rate"]
    conditions = candidate["conditions"]
    if (candidate["best_epoch"] != EPOCH or candidate["eligible"]
            or [key for key, passed in conditions.items() if not passed] != ["relative_cost_reduction"]
            or any(not math.isclose(a, b, rel_tol=0, abs_tol=5e-7) for a, b in zip(actual, EXPECTED_SCREEN, strict=True))):
        raise ValueError("Only the verified B epoch 18 board-screen result qualifies for the research exception")


def _selection(out, resolved, dev, reference_path, exported):
    from .improve_fit import screen_metrics

    reference = screen_metrics(dev, improve.read_json(reference_path))
    item = improve.candidate_record(TRIAL, out / "checkpoint", out / "dev-predictions.json", "head", EPOCH,
                                    out / "export.json", dev, reference)
    for key in ("checkpoint_files", "predictions_sha256"):
        if item[key] != exported[key]:
            raise ValueError(f"Exported B18 evidence changed: {key}")
    if (exported["status"] != "completed" or exported["identity"] != resolved["identity"]
            or exported["source_state_sha256"] != SOURCE_SHA
            or exported["cached_dev_rows"] != BOARD_ROWS):
        raise ValueError("Exported B18 is not bound to the locked source and development boards")
    for key, count in (("reload_cached_dev", BOARD_ROWS), ("reload_official_native", PROBE_COUNT)):
        check = exported[key]
        if (check["rows"] != count or check["argmax_equal"] is not True
                or not 0 <= check["max_abs_probability_error"] <= 1e-5):
            raise ValueError(f"Exported B18 prediction parity failed: {key}")
    _require_b18_screen(item)
    item.update(id=CANDIDATE, research_exception=True)
    return dict(identity=resolved["identity"], reference=reference, candidates=[item], candidate=item,
                research_exception=dict(candidate_id=CANDIDATE, source_state_sha256=SOURCE_SHA,
                                        waived_condition="relative_cost_reduction", purpose="development_diagnostic"),
                final_test_seeds_used=0)


def _finish(out, resolved, selection, exported, games):
    count = games["candidate_games"]
    stage_counts = dict(screened_out_10=10, screened_out_30=30, full_100=100)
    if (games.get("status") != "completed" or stage_counts.get(games["stage"]) != count
            or not games.get("quick_screening_decision") or games["newly_evaluated_games"] != count
            or games["gameplay_dev_seeds_used"] != count or games["final_test_seeds_used"] != 0
            or games["reference_games_reused"] != count * (len(games["results"]) - 1)
            or len(games["results"][CANDIDATE]) != count):
        raise ValueError("B18 evaluation lacks a complete staged development result")
    names = ("resolved-config.json", "export.json", "selection.json", "dev-predictions.json", "gameplay/result.json")
    report = dict(status="completed", identity=resolved["identity"], stage=games["stage"], candidate_games=count,
                  newly_evaluated_games=count, reference_games_reused=games["reference_games_reused"],
                  gameplay_dev_seeds_used=count, final_test_seeds_used=0, selection=selection,
                  export=exported, gameplay=games, artifacts={name: digest(out / name) for name in names})
    target = out / "result.json"
    prior = improve.read_json(target)
    if prior and prior["status"] == "completed":
        improve.lock_json(target, report)
    else:
        write(target, report)
    return report


def run(config_path, out, resume=False):
    config = load_config(config_path)
    out = Path(out).resolve()
    if any(out.is_relative_to(Path(config[key])) or Path(config[key]).is_relative_to(out) for key in PATHS):
        raise ValueError("B18 needs a separate output directory")
    if resume:
        if not (out / "invocation.json").is_file():
            raise ValueError("--resume requires a B18 invocation")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out):
        improve.lock_json(out / "invocation.json", dict(phase=CANDIDATE, config=config, source_sha256=SOURCE_SHA))
        return _run_locked(config, out)


def _run_locked(config, out):
    from . import native

    phase = "round6-b18:" + identity(str(out))[:12]
    with Budget(Path(config["preparation"]), phase, 16 * 3600) as budget:
        events = experiment.Events(out)
        target = out / "result.json"
        prior = improve.read_json(target)
        completed = bool(prior and prior["status"] == "completed")
        try:
            if completed:
                for relative, sha in prior["artifacts"].items():
                    path = (out / relative).resolve()
                    if not path.is_relative_to(out) or digest(path) != sha:
                        raise ValueError(f"Completed B18 evidence changed: {relative}")
            else:
                events.emit("verify_inputs", epoch=EPOCH)
            resolved, snapshot, dev, cache, reference_path = resolve_inputs(config)
            improve.lock_json(out / "resolved-config.json", resolved)
            experiment.check_budget(budget.deadline)
            native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
            exported = improve.read_json(out / "export.json")
            if exported is None:
                exported = _export(out, resolved, dev, cache, events, budget.deadline)
            selection = _selection(out, resolved, dev, reference_path, exported)
            improve.lock_json(out / "selection.json", selection)
            if not completed:
                events.emit("board_screening", R=selection["candidate"]["screen"]["R"],
                            conditions=selection["candidate"]["conditions"], research_exception=True)
            gameplay_out = out / "gameplay"
            if completed and not (gameplay_out / "result.json").is_file():
                raise ValueError("Completed B18 lacks its gameplay evidence")
            games = improve_gameplay.run(config, out, selection["candidate"], gameplay_out,
                                         budget.deadline, resume=gameplay_out.is_dir(), quick=True)
            if games["status"] != "completed":
                raise experiment.ExperimentBudgetStop(games.get("reason", "B18 development games remain incomplete"))
            improve.check_inputs_unchanged(resolved, snapshot)
            result = _finish(out, resolved, selection, exported, games)
            if not completed:
                events.emit("completed", status="completed", stage=result["stage"], games=result["candidate_games"],
                            reference_games_reused=result["reference_games_reused"])
            return result
        except experiment.ExperimentBudgetStop as error:
            stopped = dict(status="verification_budget_stopped" if completed else "budget_stopped",
                           reason=str(error), resume_required=True, final_test_seeds_used=0)
            if not completed:
                write(target, stopped)
                events.emit("budget_stop", status="stopped")
            return stopped
        except BaseException as error:
            if not completed:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = run(args.config, args.out, args.resume)
    fields = ("status", "stage", "candidate_games", "reference_games_reused", "final_test_seeds_used", "reason")
    print(json.dumps({key: report[key] for key in fields if key in report}), flush=True)


if __name__ == "__main__":
    main()

"""Measure removal of the KL penalty on the sealed second-seed 4k run."""

import argparse
from dataclasses import asdict, replace
import gc
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from . import experiment, improve, round8_retest
from .assets import FILES
from .data import digest, read, write
from .preparation import Budget, RunLock, identity
from .round6_order import artifacts
from .round7_scale import PATHS


ARM = "scale-4000-kl0"


def controlled_inputs(baseline):
    from .head_fit import FitConfig

    base_result = round8_retest.check_archive(baseline)
    base_lock = improve.read_json(baseline / "resolved-config.json")
    config = base_lock["config"]
    source = Path(base_lock["source_run"])
    seed = round8_retest.NEW_SEED
    rebuilt, prior, snapshot, _, _, seeds = round8_retest.resolve(config, source, seed)
    control = experiment.completed_trial(baseline / "training", base_lock["identity"])
    if (base_lock != rebuilt or base_result["identity"] != base_lock["identity"]
            or control != base_result["training"] or control["arm"] != round8_retest.ARM
            or control["hyperparameters"] != base_lock["training_recipe"] or control["training_seed"] != seed
            or control["hyperparameters"]["kl_weight"] != 0.15 or base_result["candidate_games"] != 10):
        raise ValueError("Expected the completed second-seed KL 0.15 control")
    recipe = replace(FitConfig(**control["hyperparameters"]), kl_weight=0.0)
    resolved = dict(schema_version=1, arm=ARM, config=config, source_run=str(source), baseline_run=str(baseline),
                    baseline_identity=base_lock["identity"], baseline_result_sha256=digest(baseline / "result.json"),
                    baseline_recipe=control["hyperparameters"], training_recipe=asdict(recipe),
                    initial_head_sha256=control["initial_head_sha256"], frozen_files=base_lock["frozen_files"],
                    source_input_lock_sha256=base_lock["source_input_lock_sha256"], train_rows=4000, dev_rows=2000,
                    correction_panel={"source_policy": "official", "rows": 400}, game_seeds=seeds[:10],
                    final_test_seeds_used=0, training_implementation={**base_lock["training_implementation"],
                                                                    "round9_kl.py": digest(Path(__file__))})
    resolved["identity"] = identity(resolved)
    return resolved, prior, snapshot


def check_initial_metrics(current, previous):
    # The archived total loss includes the KL term even at the initial head, with
    # small FP32 rounding. All teacher and action metrics must be exactly equal.
    def teacher_metrics(group):
        return {k: teacher_metrics(v) if isinstance(v, dict) else v for k, v in group.items() if k != "total_loss"}

    if current["epoch"] != 0 or previous["epoch"] != 0:
        raise ValueError("Expected epoch zero on both arms")
    for key in ("train", "dev"):
        if (teacher_metrics(current[key]) != teacher_metrics(previous[key])
                or current[key]["total_loss"] != current[key]["teacher_loss"]):
            raise ValueError(f"KL ablation initial {key} metrics do not match the control")


def train(out, resolved, events, deadline):
    import torch
    from kev.checkpoint import read_meta
    from kev.model import PointerHead
    from . import head_fit, improve_fit, native, round7_fit, round8_inputs

    folder = out / "training"
    folder.mkdir(exist_ok=True)
    run_id = resolved["identity"]
    if previous := experiment.completed_trial(folder, run_id):
        return previous
    started = time.monotonic()
    config = resolved["config"]
    rows, dev, train_features, dev_features = round8_inputs.load_features(
        Path(resolved["source_run"]), config, config["device"], deadline)
    meta = read_meta(config["checkpoint"])
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(config["device"])
    head.load_state_dict(meta.head)
    if round7_fit._state_hash(head.state_dict()) != resolved["initial_head_sha256"]:
        raise ValueError("The control and KL ablation must start from the same official head")
    recipe = head_fit.FitConfig(**resolved["training_recipe"])
    state = experiment.load_fit_state(folder, run_id)
    events.emit("head_fit", trial=ARM, seed=recipe.seed, kl_weight=recipe.kl_weight, train_rows=len(rows))

    def save_epoch(checkpoint):
        experiment.save_fit_state(folder, checkpoint, run_id)
        item = checkpoint["history"][-1]
        events.emit("head_fit_epoch", trial=ARM, epoch=item["epoch"], best_epoch=checkpoint["best_epoch"],
                    dev_teacher_loss=item["dev"]["teacher_loss"])

    try:
        state = head_fit.fit(head, rows, train_features, dev, dev_features, config=recipe,
                             state=state, on_epoch=save_epoch, deadline=deadline)
    except head_fit.BudgetStop as error:
        experiment.save_fit_state(folder, error.state, run_id)
        raise experiment.ExperimentBudgetStop(str(error)) from error
    experiment.save_fit_state(folder, state, run_id)
    history = state["history"]
    old_history = improve.read_json(Path(resolved["baseline_run"]) / "training" / "history.json")
    check_initial_metrics(history[0], old_history[0])
    best_epoch = state["best_epoch"]
    if (state["config"] != asdict(recipe) or best_epoch != min(history, key=lambda r: r["dev"]["teacher_loss"])["epoch"]
            or any(item[k]["total_loss"] != item[k]["teacher_loss"] for item in history for k in ("train", "dev"))):
        raise ValueError("The fit history or best epoch disagrees with the KL-zero objective")
    write(folder / "history.json", history)
    head_fit.load_best_head(head, state).requires_grad_(False).eval()
    expected = improve_fit.predict(head, dev, dev_features)
    checkpoint = experiment.save_best_checkpoint(folder, dict(config, mode="frozen_encoder_head_only"), meta,
                                                 state["best_head_state"], run_id, best_epoch)
    loaded_meta = read_meta(str(checkpoint))
    record = loaded_meta.extra["kev2048_experiment"]
    files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    if (record["identity"] != run_id or record["best_epoch"] != best_epoch or loaded_meta.temperature != 1.0
            or set(loaded_meta.head) != set(head.state_dict())
            or any(not torch.equal(loaded_meta.head[k].cpu(), v.cpu()) for k, v in head.state_dict().items())
            or any(files[name] != resolved["frozen_files"]["checkpoint/" + name] for name in FILES)):
        raise ValueError("Published KL-zero head or frozen model files differ")
    tokenizer, model, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
    loaded = improve_fit.predict(model.head, dev, dev_features)
    parity = experiment.assert_prediction_parity(expected, loaded)
    probe = experiment.stratified_indices(dev)
    native_parity = native.parity(tokenizer, model, [dev[i] for i in probe], [dev_features[i] for i in probe])
    write(folder / "dev-predictions.json", loaded)
    pointer = improve.read_json(folder / "state.json")
    evidence = {name: digest(folder / name) for name in ("history.json", "dev-predictions.json", "state.json", pointer["file"])}
    report = dict(status="completed", identity=run_id, arm=ARM, train_rows=len(rows), dev_rows=len(dev),
                  training_seed=recipe.seed, hyperparameters=asdict(recipe), initial_head_sha256=resolved["initial_head_sha256"],
                  initial_teacher_metrics_equal=True, best_epoch=best_epoch, completed_epochs=history[-1]["epoch"],
                  stop_reason=state["stopped"], total_update_steps=history[-1]["epoch"] * math.ceil(len(rows)/recipe.batch_size),
                  best_dev_teacher_loss=state["best_dev_teacher_loss"], checkpoint_files=files, artifacts=evidence,
                  reload_cached_dev=parity, reload_official_native=native_parity, screen=improve_fit.screen_metrics(dev, loaded),
                  elapsed_seconds=time.monotonic()-started)
    improve.lock_json(folder / "result.json", report)
    events.emit("training_completed", epoch=best_epoch, dev_teacher_loss=report["best_dev_teacher_loss"])
    return report


def run(baseline, out, *, resume=False, training_only=False):
    from . import native

    baseline, out = Path(baseline).resolve(), Path(out).resolve()
    old = improve.read_json(baseline / "resolved-config.json")
    if not old:
        raise ValueError("Missing KL 0.15 control")
    inputs = [baseline, Path(old["source_run"]), *(Path(old["config"][n]) for n in PATHS)]
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in inputs):
        raise ValueError("Output must be separate from the control and training inputs")
    if resume:
        if not (out / "resolved-config.json").is_file():
            raise ValueError("Resume requires an initialized KL-zero run")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out), Budget(Path(old["config"]["preparation"]), "round9-kl0:" + identity(str(out))[:12], 16*3600) as budget:
        events = experiment.Events(out)
        completed = improve.read_json(out / "result.json")
        if completed and completed["artifacts"] != artifacts(out):
            raise ValueError("Completed KL experiment evidence changed")
        resolved, prior, snapshot = controlled_inputs(baseline)
        improve.lock_json(out / "resolved-config.json", resolved)
        config = resolved["config"]
        if not completed:
            native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
        result = train(out, resolved, events, budget.deadline)
        candidate = dict(round8_retest.candidate_for(out, result), id=ARM)
        improve.lock_json(out / "candidate.json", dict(identity=resolved["identity"], candidate=candidate, final_test_seeds_used=0))
        if training_only:
            return dict(status="training_completed", best_epoch=result["best_epoch"], final_test_seeds_used=0)
        gc.collect()
        from . import round9_corrections, round9_games

        improve.lock_json(out / "evaluation-code.json", {m.__name__: digest(Path(m.__file__)) for m in (round9_corrections, round9_games)})
        corrections = round9_corrections.compare(read(Path(config["data"]) / "dev.jsonl"),
            improve.read_json(baseline / "training" / "dev-predictions.json"), improve.read_json(Path(candidate["predictions"])))
        improve.lock_json(out / "corrections.json", corrections)
        games = round9_games.run(config, baseline, out, candidate, out / "gameplay", budget.deadline)
        if games.get("status") != "completed" or games["candidate_games"] != 10 or games["final_test_seeds_used"] != 0:
            raise experiment.ExperimentBudgetStop("Fixed ten-game evaluation is incomplete")
        improve.check_inputs_unchanged(prior, snapshot)
        round8_retest.check_archive(baseline)
        report = dict(status="completed", identity=resolved["identity"], arm=ARM, training=result,
                      corrections="corrections.json", gameplay="gameplay/result.json", candidate_games=10,
                      reused_kl015_games=games["reference_games_reused"], final_test_seeds_used=0, artifacts=artifacts(out))
        improve.lock_json(out / "result.json", report)
        if not completed:
            events.emit("completed", status="completed", games=10)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    result = run(args.baseline, args.out, resume=args.resume, training_only=args.training_only)
    print(json.dumps({k: result[k] for k in ("status", "best_epoch", "candidate_games", "final_test_seeds_used") if k in result}))

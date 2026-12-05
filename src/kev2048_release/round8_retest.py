"""Repeat the sealed 4k run with a second minibatch-shuffle seed."""

import argparse
from dataclasses import asdict, replace
import gc
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

from . import experiment, improve
from .assets import FILES
from .data import digest, write
from .preparation import Budget, RunLock, identity, load_plan, runtime_identity
from .round6_order import artifacts
from .round7_growth import GATES, ordered_prefix
from .round7_scale import PATHS, load_config


ORIGINAL = "scale-4000"
ARM = "scale-4000-retest"
NEW_SEED = 96730100


def second_recipe(original, seed):
    from .head_fit import FitConfig

    recipe = FitConfig(**original)
    if type(seed) is not int or abs(seed - recipe.seed) < recipe.max_epochs:
        raise ValueError("Choose a seed with a disjoint seed-plus-epoch shuffle range for this replicate")
    return replace(recipe, seed=seed)


def check_archive(source):
    primary = source / "result.json"
    previous = improve.read_json(primary)
    proof = improve.read_json(source / "verification.json")
    if (not previous or previous.get("status") != "completed" or previous.get("final_test_seeds_used") != 0
            or not proof or proof["completed_resume"]["after"]["result_sha256"] != digest(primary)
            or previous["artifacts"] != artifacts(source)):
        raise ValueError("The sealed training-size comparison or its evidence changed")
    return previous


def resolve(config, source, seed):
    previous = check_archive(source)
    prior = improve.read_json(source / "resolved-config.json")
    if (prior["identity"] != identity({k: v for k, v in prior.items() if k != "identity"})
            or previous["identity"] != prior["identity"] or prior["config"] != config
            or prior["runtime"] != runtime_identity() or prior["evaluation_gates"] != GATES):
        raise ValueError("Source configuration, runtime or development gates changed")
    snapshot, frozen = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    frozen["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    if frozen != prior["files"]:
        raise ValueError("The official initialization or frozen encoder differs from the original 4k run")
    improve.check_inputs_unchanged(prior, snapshot)
    folder = source / "arms" / ORIGINAL
    trial = experiment.completed_trial(folder, prior["identity"])
    original_games = improve.read_json(source / "gameplay" / "result.json")["results"][ORIGINAL]
    plan = load_plan(Path(config["preparation"]))
    original_games = ordered_prefix(original_games, plan["seeds"]["gameplay_dev"])
    if (trial["train_rows"] != 4000 or trial["dev_rows"] != 2000 or len(original_games) != 10
            or len(set(plan["seeds"]["final_test"])) != 500
            or set(plan["seeds"]["gameplay_dev"]).intersection(plan["seeds"]["final_test"])):
        raise ValueError("Expected the first 10 fixed games and sealed 4k training/2k development boards")
    old = trial["hyperparameters"]
    recipe = second_recipe(old, seed)
    resolved = dict(schema_version=1, config=config, source_run=str(source), source_identity=prior["identity"],
                    source_result_sha256=digest(source / "result.json"),
                    source_trial_sha256=digest(folder / "result.json"),
                    source_input_lock_sha256=digest(folder / "input-lock.json"),
                    initial_head_sha256=trial["initial_head_sha256"], frozen_files=frozen,
                    original_recipe=old, training_recipe=asdict(recipe), training_size=4000, dev_boards=2000,
                    original_shuffle_seeds=[old["seed"] + 1, old["seed"] + old["max_epochs"]],
                    replicate_shuffle_seeds=[seed + 1, seed + recipe.max_epochs],
                    original_first_ten={str(t): sum(r["max_tile"] >= t for r in original_games) for t in (128, 256)},
                    gates=GATES, primary_tile=256, final_test_seeds_used=0,
                    training_implementation={n: digest(Path(__file__).with_name(n))
                                             for n in ("round8_retest.py", "round8_inputs.py", "head_fit.py")})
    resolved["identity"] = identity(resolved)
    return resolved, prior, snapshot, trial, original_games, plan["seeds"]["gameplay_dev"]


def fit(out, resolved, original, events, deadline):
    import torch
    from kev.checkpoint import read_meta
    from kev.model import PointerHead
    from . import head_fit, improve_fit, native, round7_fit, round8_inputs

    folder = out / "training"
    folder.mkdir(exist_ok=True)
    run_id = resolved["identity"]
    if report := experiment.completed_trial(folder, run_id):
        return report
    config = resolved["config"]
    source = Path(resolved["source_run"])
    started = time.monotonic()
    train, dev, train_features, dev_features = round8_inputs.load_features(source, config, config["device"], deadline)
    recipe = head_fit.FitConfig(**resolved["training_recipe"])
    meta = read_meta(config["checkpoint"])
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(config["device"])
    head.load_state_dict(meta.head)
    if round7_fit._state_hash(head.state_dict()) != resolved["initial_head_sha256"]:
        raise ValueError("The replicate does not start from the original official head")
    dev_refs = head_fit._frozen_reference(head, dev_features)
    state = experiment.load_fit_state(folder, run_id)
    events.emit("retest_head_fit", seed=recipe.seed, train_rows=len(train), dev_rows=len(dev),
                completed_epochs=state["next_epoch"] - 1 if state else 0)

    def save_epoch(checkpoint):
        experiment.save_fit_state(folder, checkpoint, run_id)
        entry = checkpoint["history"][-1]
        events.emit("retest_epoch", epoch=entry["epoch"], best_epoch=checkpoint["best_epoch"],
                    dev_teacher_loss=entry["dev"]["teacher_loss"])

    try:
        state = head_fit.fit(head, train, train_features, dev, dev_features, config=recipe,
                             state=state, on_epoch=save_epoch, deadline=deadline)
    except head_fit.BudgetStop as error:
        experiment.save_fit_state(folder, error.state, run_id)
        raise experiment.ExperimentBudgetStop("4k replicate stopped at the last complete epoch") from error
    experiment.save_fit_state(folder, state, run_id)
    history = state["history"]
    old_initial = improve.read_json(source / "arms" / ORIGINAL / "history.json")[0]
    if (state["config"] != asdict(recipe) or history[0]["epoch"] != 0
            or any(history[0][k] != old_initial[k] for k in ("train", "dev"))):
        raise ValueError("The initial 4k training and development metrics differ from the original")
    write(folder / "history.json", history)
    epoch = state["best_epoch"]
    head_fit.load_best_head(head, state).requires_grad_(False).eval()
    metrics, expected = head_fit.evaluate_head(head, dev, dev_features, references=dev_refs, kl_weight=recipe.kl_weight)
    if abs(metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
        raise ValueError("The replicate's restored best epoch disagrees with its selection loss")
    checkpoint = experiment.save_best_checkpoint(folder, dict(config, mode="frozen_encoder_head_only"), meta,
                                                 state["best_head_state"], run_id, epoch)
    saved = read_meta(str(checkpoint))
    record = saved.extra["kev2048_experiment"]
    if (record["identity"] != run_id or record["best_epoch"] != epoch or saved.temperature != 1.0
            or set(saved.head) != set(state["best_head_state"])
            or any(not torch.equal(saved.head[k].cpu(), val.cpu()) for k, val in state["best_head_state"].items())
            or any(digest(checkpoint / name) != resolved["frozen_files"]["checkpoint/" + name] for name in FILES)):
        raise ValueError("Published 4k replicate differs from its selected head or frozen assets")
    tokenizer, model, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
    loaded = improve_fit.predict(model.head, dev, dev_features)
    replay = experiment.assert_prediction_parity(expected, loaded)
    indices = experiment.stratified_indices(dev)
    probe = native.parity(tokenizer, model, [dev[i] for i in indices], [dev_features[i] for i in indices])
    write(folder / "dev-predictions.json", loaded)
    state_ptr = improve.read_json(folder / "state.json")
    sealed = {p: digest(folder / p) for p in ("history.json", "dev-predictions.json", "state.json", state_ptr["file"])}
    report = dict(status="completed", identity=run_id, arm=ARM, train_rows=len(train), dev_rows=len(dev),
                  training_seed=recipe.seed, hyperparameters=asdict(recipe), best_epoch=epoch,
                  completed_epochs=history[-1]["epoch"], stop_reason=state["stopped"],
                  total_update_steps=history[-1]["epoch"] * math.ceil(len(train)/recipe.batch_size),
                  initial_metrics_equal=True, initial_head_sha256=resolved["initial_head_sha256"],
                  checkpoint_files={name: digest(checkpoint / name) for name in ("head.pt", *FILES)},
                  screen=improve_fit.screen_metrics(dev, loaded), dev_buckets=round7_fit._bucket_metrics(dev, loaded),
                  best_dev_teacher_loss=metrics["teacher_loss"], original_best_dev_teacher_loss=original["best_dev_teacher_loss"],
                  reload_cached_dev=replay, reload_official_native=probe, elapsed_seconds=time.monotonic()-started,
                  artifacts=sealed)
    improve.lock_json(folder / "result.json", report)
    events.emit("retest_training_completed", best_epoch=epoch, completed_epochs=history[-1]["epoch"], R=report["screen"]["R"])
    return report


def candidate_for(out, report):
    folder = out / "training"
    return dict(id=ARM, train_rows=4000, training_kind="head", best_epoch=report["best_epoch"],
                checkpoint=str(folder / "checkpoint"), checkpoint_files=report["checkpoint_files"],
                predictions=str(folder / "dev-predictions.json"), predictions_sha256=report["artifacts"]["dev-predictions.json"],
                trial_result=str(folder / "result.json"), trial_result_sha256=digest(folder / "result.json"),
                screen=report["screen"])


def comparison(original, new_rows, seeds):
    from statistics import median
    from .round7_growth import passes, summary

    new = ordered_prefix(new_rows, seeds)
    first = new[:10]
    if ([r["seed"] for r in original] != [r["seed"] for r in first] or len(new) not in (10, 30, 100)
            or (len(new) > 10) != passes(first)
            or (len(new) >= 30 and (len(new) == 100) != passes(new[:30]))):
        raise ValueError("4k replicate results disagree with fixed seeds or promotion gates")
    shifts = {}
    for tile in (128, 256, 512):
        before = {r["seed"] for r in original if r["max_tile"] >= tile}
        after = {r["seed"] for r in first if r["max_tile"] >= tile}
        shifts[str(tile)] = dict(original=len(before), replicate=len(after), gained=sorted(after-before),
                                 lost=sorted(before-after), same_successes=sorted(before & after))
    differences = [b["score"]-a["score"] for a, b in zip(original, first, strict=True)]
    return dict(original_first_ten=summary(original), replicate_first_ten=summary(first), paired_tiles=shifts,
                paired_scores=dict(higher=sum(d > 0 for d in differences), lower=sum(d < 0 for d in differences),
                                   tied=differences.count(0), median_difference=median(differences)),
                matched_original_256_count=shifts["256"]["replicate"] >= shifts["256"]["original"],
                passed_ten_game_gate=passes(first), reached_100_game_goal=len(new) == 100 and passes(new),
                replicate_stages={str(n): summary(new[:n]) for n in (10, 30, 100) if len(new) >= n})


def run(config_path, source, out, seed=NEW_SEED, resume=False):
    from . import native

    config = load_config(config_path)
    source, out = Path(source).resolve(), Path(out).resolve()
    inputs = [source, *(Path(config[k]) for k in PATHS)]
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in inputs):
        raise ValueError("Use a separate output directory for the replicate")
    if resume:
        if not (out / "plan.json").is_file():
            raise ValueError("Resume requires an initialized 4k replicate")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out), Budget(Path(config["preparation"]), "round8-retest:" + identity(str(out))[:12], 16*3600) as budget:
        improve.lock_json(out / "plan.json", dict(source_run=str(source), config=config, new_seed=seed,
                                                  original_arm=ORIGINAL, dev_gates=GATES, final_test_seeds_used=0))
        events = experiment.Events(out)
        previous = improve.read_json(out / "result.json")
        if previous and artifacts(out) != previous["artifacts"]:
            raise ValueError("Completed replicate evidence changed")
        try:
            resolved, prior, snapshot, original, original_games, seeds = resolve(config, source, seed)
            improve.lock_json(out / "resolved-config.json", resolved)
            experiment.check_budget(budget.deadline)
            if not previous:
                native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
            elif not (out / "training" / "result.json").is_file() or not (out / "gameplay" / "result.json").is_file():
                raise ValueError("Completed replicate is missing its training or gameplay result")
            training = fit(out, resolved, original, events, budget.deadline)
            candidate = candidate_for(out, training)
            improve.lock_json(out / "candidate.json", dict(identity=resolved["identity"], candidate=candidate,
                                                          final_test_seeds_used=0))
            gc.collect()
            from . import round8_games

            game_dir = out / "gameplay"
            games = round8_games.run(config, source, out, candidate, game_dir, budget.deadline, resume=game_dir.exists())
            if games["status"] != "completed":
                raise experiment.ExperimentBudgetStop(games.get("reason", "4k replicate development games incomplete"))
            if games["final_test_seeds_used"] != 0:
                raise ValueError("Unexpected test seeds in the 4k replicate")
            compared = comparison(original_games, games["results"][ARM], seeds)
            improve.check_inputs_unchanged(prior, snapshot)
            check_archive(source)
            report = dict(status="completed", identity=resolved["identity"], training=training, comparison=compared,
                          candidate_games=games["candidate_games"], final_test_seeds_used=0, artifacts=artifacts(out))
            improve.lock_json(out / "result.json", report)
            if not previous:
                events.emit("completed", status="completed", games=games["candidate_games"],
                            matched_original_256_count=compared["matched_original_256_count"])
            return report
        except experiment.ExperimentBudgetStop as error:
            if not previous:
                events.emit("budget_stop", status="stopped", reason=str(error))
            return dict(status="budget_stopped", reason=str(error), final_test_seeds_used=0)
        except BaseException as error:
            if not previous:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:450])
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, default=NEW_SEED)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run(args.config, args.source_run, args.out, args.training_seed, args.resume)
    print(json.dumps({k: result[k] for k in ("status", "candidate_games", "final_test_seeds_used", "reason")
                      if k in result}, ensure_ascii=False))

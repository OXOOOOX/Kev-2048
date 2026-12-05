"""Matched original-2k versus alternating action order, following the B18 game screen."""

import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, improve
from .assets import FILES
from .data import digest
from .preparation import Budget, RunLock, identity
from .round6_selection import CONTROL, EPOCHS, ORDER_ARM, archived_control, incumbent, panel_measurements, screen_head, select_epoch


def resolve(config, b18_dir, deadline):
    from . import improve_gameplay, staged_gameplay
    from .improve_fit import screen_metrics
    from .round6_b18 import SOURCE_SHA

    resolved, snapshot, rows, _, references, _ = improve.resolve_inputs(dict(config, head_reference=config["control_run"]))
    b18 = improve.read_json(b18_dir / "result.json")
    gameplay = improve.read_json(b18_dir / "gameplay" / "result.json")
    b18_config = improve.read_json(b18_dir / "resolved-config.json")
    b18_selection = improve.read_json(b18_dir / "selection.json")
    baseline_source = Path(config["reference_run"])
    if (not b18 or b18.get("status") != "completed" or b18.get("final_test_seeds_used") != 0
            or not b18_config or b18_config["identity"] != identity({k: v for k, v in b18_config.items() if k != "identity"})
            or b18["identity"] != b18_config["identity"] or b18_config["config"] != config
            or not b18_selection or b18_selection["research_exception"]["source_state_sha256"] != SOURCE_SHA
            or b18_selection["candidate"]["id"] != "head8000-b18" or b18["gameplay"] != gameplay
            or not gameplay or gameplay.get("status") != "completed" or gameplay.get("final_test_seeds_used") != 0
            or gameplay["candidate_games"] != b18["candidate_games"] or b18["candidate_games"] not in (10, 30, 100)
            or gameplay["reference_source_files"]["result.json"] != digest(baseline_source / "result.json")
            or "head8000-b18" not in gameplay["results"]):
        raise ValueError("The completed B18 screen from the original reference games is required")
    for name, sha in b18["artifacts"].items():
        path = (b18_dir / name).resolve()
        if not path.is_relative_to(b18_dir) or digest(path) != sha:
            raise ValueError(f"B18 source evidence changed: {name}")
        resolved["references"][str(path)] = sha
    # A completed game report forces the existing verifier down its replay-only path.
    # This also replays the three original arms before their scores are used for ranking.
    audited = improve_gameplay.run(config, b18_dir, b18_selection["candidate"], b18_dir / "gameplay",
                                   deadline, resume=True, quick=True)
    if audited["status"] == "verification_budget_stopped":
        raise experiment.ExperimentBudgetStop(audited["reason"])
    if staged_gameplay.canonical(audited) != gameplay:
        raise ValueError("B18 report differs from the replayed evidence")
    for name, sha in b18["export"]["checkpoint_files"].items():
        resolved["references"][str(b18_dir / "checkpoint" / name)] = sha
    game_dir = b18_dir / "gameplay"
    for name in ("resolved-config.json", "inference-plan.json", "quick-screening-decision.json",
                 "screening-decision.json", "screening-30.json"):
        path = game_dir / name
        if path.is_file():
            resolved["references"][str(path)] = digest(path)
    baseline_report = improve.read_json(baseline_source / "result.json")
    for directory, arms in ((baseline_source, baseline_report["results"]),
                            (b18_dir / "gameplay", {"head8000-b18": gameplay["results"]["head8000-b18"]})):
        for arm, episodes in arms.items():
            for episode in episodes:
                folder = directory / arm / str(episode["seed"])
                resolved["references"][str(folder / "moves.jsonl")] = episode["moves_sha256"]
                for name in ("identity.json", "result.json"):
                    resolved["references"][str(folder / name)] = digest(folder / name)
    control = archived_control(config)
    for saved in control.values():
        resolved["references"][saved["path"]] = saved["sha256"]
    for path in (b18_dir / "resolved-config.json", b18_dir / "selection.json", b18_dir / "result.json",
                 b18_dir / "gameplay" / "result.json", Path(config["control_run"]) / CONTROL / "history.json"):
        resolved["references"][str(path)] = digest(path)
    for module in ("round6_order.py", "round6_selection.py", "round6_views.py", "round6_fit.py", "round6_b18.py"):
        resolved["implementation_sha256"][module] = digest(Path(__file__).with_name(module))
    resolved.update(config=config, b18_run=str(b18_dir), control_epochs=control, epochs=list(EPOCHS),
                    epochs_trained=22, views_per_board={"normal": 11, "reverse": 11}, probe_stage_counts=[64, 64, 64],
                    checkpoint_selection="stage_guards_then_lowest_R_then_earliest", inference_order="original",
                    board_reference="original_2k_kl015", final_test_seeds_used=0)
    resolved.pop("diagnostic_indices_sha256")
    del resolved["identity"]
    resolved["identity"] = identity(resolved)
    return resolved, snapshot, rows, screen_metrics(rows["dev"], references["2k-kl015"]), gameplay


def compare_epochs(head, run_id, out, config, resolved, rows, features, reference):
    import math
    import torch
    from . import round6_fit

    trial = Path(config["control_run"]) / CONTROL
    official = improve.read_json(trial / "dev-predictions.json")
    history = improve.read_json(trial / "history.json")
    mixed_history = improve.read_json(out / "fit" / "history.json")
    if ([entry["epoch"] for entry in mixed_history] != list(range(1, 23))
            or any(entry["view_counts"] != {"normal": 1000, "reverse": 1000} for entry in mixed_history)):
        raise ValueError("Expected 22 complete epochs with 1,000 original and 1,000 reversed presentations each")
    scores, states = {}, {}
    for arm in ("original", "alternating"):
        arm_screens = {}
        states[arm] = {}
        for epoch in EPOCHS:
            if arm == "original":
                saved = resolved["control_epochs"][str(epoch)]
                if digest(saved["path"]) != saved["sha256"]:
                    raise ValueError("Original control state changed")
                payload = torch.load(saved["path"], map_location="cpu", weights_only=True)
                state = payload["state"]["head_state"]
            else:
                state = round6_fit.load_epoch(out / "fit", run_id, epoch)
            head.load_state_dict(state)
            screen, predictions = screen_head(head, rows, features)
            if arm == "original":
                nll = math.fsum(-math.log(sum(p for a, p in zip(row["valid_moves"], pred["probabilities"], strict=True)
                                              if a in row["best_actions"])) for row, pred in zip(rows, predictions, strict=True))
                if (abs(nll / len(rows) - history[epoch]["dev"]["teacher_loss"]) > 1e-5
                        or sum(p["best_hit"] for p in predictions) != history[epoch]["dev"]["best_hits"]):
                    raise ValueError(f"Control epoch {epoch} does not reproduce its recorded development metrics")
                if epoch == 22:
                    experiment.assert_prediction_parity(official, predictions)
            elif screen != mixed_history[epoch - 1]["dev"]["screen"]:
                raise ValueError(f"Retained alternating state does not reproduce epoch {epoch}")
            arm_screens[epoch] = screen
            states[arm][epoch] = state
        scores[arm] = select_epoch(arm_screens, reference)
    return scores, states


def compare_orders(out, head, dev, features, indices, alternatives, scores, states):
    from .improve_fit import predict

    panel_rows = [dev[i] for i in indices]
    panel_features = [features[i] for i in indices]
    summary, detail = {}, {}
    epochs = {22}
    epochs.update(selection["selected_epoch"] for selection in scores.values() if selection["selected_epoch"])
    for arm in scores:
        summary[arm], detail[arm] = {}, {}
        for epoch in sorted(epochs):
            head.load_state_dict(states[arm][epoch])
            normal = predict(head, panel_rows, panel_features)
            other = {order: (rows, predict(head, rows, encoded)) for order, (rows, encoded) in alternatives.items()}
            measurements, records = panel_measurements(panel_rows, normal, other)
            summary[arm][str(epoch)], detail[arm][str(epoch)] = measurements, records
    improve.lock_json(out / "order-panel-predictions.json", dict(indices=indices, arms=detail))
    improve.lock_json(out / "order-panel.json", dict(indices=indices, arms=summary))
    return summary


def publish(out, config, resolved, head_state, epoch, role, head, meta, dev, features):
    import torch
    from kev.checkpoint import read_meta
    from . import native
    from .improve_fit import predict

    folder = out / "alternating"
    folder.mkdir(exist_ok=True)
    checkpoint = folder / "checkpoint"
    if not checkpoint.exists():
        experiment.save_best_checkpoint(folder, dict(config, mode="matched_order_head"), meta, head_state,
                                        resolved["identity"], epoch)
    saved = read_meta(str(checkpoint))
    provenance = saved.extra["kev2048_experiment"]
    changed = improve.changed_count(head_state, meta.head)
    if (provenance["identity"] != resolved["identity"] or provenance["best_epoch"] != epoch
            or set(saved.head) != set(head_state) or not changed
            or any(not torch.equal(saved.head[key].cpu(), value.cpu()) for key, value in head_state.items())
            or any(digest(checkpoint / name) != resolved["files"]["checkpoint/" + name] for name in FILES)):
        raise ValueError("Published order checkpoint differs from its chosen state or frozen assets")
    head.load_state_dict(head_state)
    expected = predict(head, dev, features)
    tokenizer, model, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
    predictions = predict(model.head, dev, features)
    cached = experiment.assert_prediction_parity(expected, predictions)
    indices = experiment.stratified_indices(dev)
    probe = native.parity(tokenizer, model, [dev[i] for i in indices], [features[i] for i in indices])
    probe["argmax_equal"] = True
    improve.lock_json(folder / "dev-predictions.json", predictions)
    checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    report = dict(status="completed", identity=resolved["identity"], epoch=epoch, checkpoint_role=role,
                  changed_parameters=changed,
                  checkpoint_files=checkpoint_files, reload_cached_dev=cached, reload_official_native=probe,
                  predictions_sha256=digest(folder / "dev-predictions.json"))
    improve.lock_json(folder / "result.json", report)
    return report


def train_and_screen(out, config, resolved, rows, reference, events, deadline):
    import torch
    from kev.checkpoint import read_meta
    from kev.model import PointerHead
    from . import round6_fit, round6_views

    train, dev = rows["subset"], rows["dev"]
    normal, reverse, dev_features, indices, alternative, view_report = round6_views.prepare(
        config, out, rows["train"], train, dev, events, deadline)
    groups = round6_views.half_groups(train)
    if len(groups) != 2000 or groups.count(0) != 1000 or groups.count(1) != 1000:
        raise ValueError("Alternating training needs two fixed halves of 1,000 boards")
    meta = read_meta(config["checkpoint"])
    head = PointerHead(normal[0][0].numel(), meta.head_dim).to(config["device"])
    head.load_state_dict(meta.head)
    fit_dir = out / "fit"
    fit_dir.mkdir(exist_ok=True)
    fit = round6_fit.fit(head, train, round6_views.reverse_rows(train), normal, reverse, groups, dev, dev_features,
                         fit_dir, resolved["identity"], events, deadline)
    del normal, reverse
    head.requires_grad_(False).eval()
    scores, states = compare_epochs(head, resolved["identity"], out, config, resolved, dev, dev_features, reference)
    improve.lock_json(out / "epoch-comparison.json", scores)
    panel = compare_orders(out, head, dev, dev_features, indices, alternative, scores, states)
    selected = scores["alternating"]["selected_epoch"]
    export_epoch = selected or 22
    folder = out / "alternating"
    published = publish(out, config, resolved, states["alternating"][export_epoch], export_epoch,
                        "phase_guard_selection" if selected else "fixed_epoch_22_diagnostic",
                        head, meta, dev, dev_features)
    record = improve.candidate_record(ORDER_ARM, folder / "checkpoint", folder / "dev-predictions.json",
                                      "head", export_epoch, folder / "result.json", dev, reference)
    record["id"] = ORDER_ARM
    if (record["eligible"] != scores["alternating"]["eligible"] or
            record["checkpoint_files"] != published["checkpoint_files"]):
        raise ValueError("Published checkpoint and predeclared board selection disagree")
    record["selected_epoch"] = selected
    selection = dict(identity=resolved["identity"], reference=reference, candidates=[record],
                     candidate=record if record["eligible"] else None, final_test_seeds_used=0)
    improve.lock_json(out / "selection.json", selection)
    events.emit("order_board_screen", selected_epoch=selected, diagnostic_epoch=export_epoch,
                R=record["screen"]["R"], qualified=record["eligible"], panel_rows=len(indices))
    report = dict(identity=resolved["identity"], epochs=scores, features=view_report, training=fit, panel=panel,
                  publication=published, selection=selection)
    del states, head, alternative, dev_features
    torch.cuda.empty_cache()
    return report


def artifacts(out, *, training_only=False):
    excluded = {"progress.jsonl", "status.json", "run.lock"}
    root_excluded = {"verification.json", "result.json"}
    if training_only:
        root_excluded.add("training-result.json")
    paths = []
    for path in out.rglob("*"):
        relative = path.relative_to(out)
        if (path.is_file() and path.name not in excluded and relative.as_posix() not in root_excluded
                and path.suffix != ".tmp" and "incomplete" not in relative.parts
                and (not training_only or relative.parts[0] != "gameplay")):
            paths.append(relative.as_posix())
    return {name: digest(out / name) for name in sorted(paths)}


def run(config_path, out, b18_run, resume=False):
    from . import improve_gameplay, native, round6_views
    from .round6_b18 import load_config

    config = load_config(config_path)
    out, b18_dir = Path(out).resolve(), Path(b18_run).resolve()
    if out == b18_dir or out.is_relative_to(b18_dir) or b18_dir.is_relative_to(out):
        raise ValueError("The B18 and order experiment require separate output directories")
    if resume:
        if not out.is_dir():
            raise ValueError("Missing order experiment to resume")
    else:
        out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with RunLock(out), Budget(Path(config["preparation"]), "round6-order:" + identity(str(out))[:12], 16*3600) as budget:
        events = experiment.Events(out)
        previous = improve.read_json(out / "result.json")
        try:
            if previous and artifacts(out) != previous["artifacts"]:
                raise ValueError("Completed order experiment evidence has changed")
            resolved, snapshot, rows, reference, b18_games = resolve(config, b18_dir, budget.deadline)
            improve.lock_json(out / "resolved-config.json", resolved)
            experiment.check_budget(budget.deadline)
            if not previous:
                native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
            training = improve.read_json(out / "training-result.json")
            if training:
                if (training["identity"] != resolved["identity"]
                        or training["artifacts"] != artifacts(out, training_only=True)):
                    raise ValueError("Order training, cached views, or selection evidence changed")
                audit = round6_views.verify(config, out, rows["train"], rows["subset"], rows["dev"], budget.deadline)
                if audit != training["features"]:
                    raise ValueError("Verified order feature report differs from the training evidence")
            else:
                if previous:
                    raise ValueError("Missing completed training")
                events.emit("prepare_order_features")
                training = train_and_screen(out, config, resolved, rows, reference, events, budget.deadline)
                training["artifacts"] = artifacts(out, training_only=True)
                improve.lock_json(out / "training-result.json", training)
            candidate = training["selection"]["candidate"]
            game_dir = out / "gameplay"
            games = None
            if candidate:
                if previous and not (game_dir / "result.json").is_file():
                    raise ValueError("Missing completed order games")
                games = improve_gameplay.run(config, out, candidate, game_dir, budget.deadline,
                                             resume=game_dir.is_dir(), quick=True)
                if games["status"] != "completed":
                    raise experiment.ExperimentBudgetStop(games.get("reason", "Order development games incomplete"))
            elif game_dir.exists():
                raise ValueError("Gameplay evidence exists for an ineligible order candidate")
            baseline = improve.read_json(Path(config["reference_run"]) / "result.json")["results"]
            choice = incumbent(baseline, [("head8000-b18", b18_games), (ORDER_ARM, games)])
            improve.check_inputs_unchanged(resolved, snapshot)
            report = dict(status="completed", identity=resolved["identity"],
                          stage=games["stage"] if games else "no_order_board_candidate",
                          training=training, incumbent=choice, b18_stage=b18_games["stage"],
                          b18_candidate_games=b18_games["candidate_games"],
                          order_candidate_games=games["candidate_games"] if games else 0,
                          gameplay=games, final_test_seeds_used=0, artifacts=artifacts(out))
            improve.lock_json(out / "result.json", report)
            if not previous:
                events.emit("completed", status="completed", stage=report["stage"], selected=choice["selected"])
            return report
        except experiment.ExperimentBudgetStop as error:
            if not previous:
                events.emit("budget_stop", status="stopped", reason=str(error))
            return dict(status="budget_stopped", reason=str(error), final_test_seeds_used=0)
        except BaseException as error:
            if not previous:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise

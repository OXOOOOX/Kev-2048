"""Predeclared epoch and gameplay decisions for the matched action-order experiment."""

from collections import Counter
import math
from pathlib import Path

from .data import digest
from .game import DIRS
from .improve import gate, read_json
from .improve_fit import action_costs, screen_metrics
from .staged_gameplay import score_vector


EPOCHS = (6, 10, 14, 18, 22)
CONTROL = "lr8e-5-kl015"
ORDER_ARM = "head2000-order"


def archived_control(config):
    """Identify the actual head at each epoch, including identical final-state copies."""
    import torch

    directory = Path(config["control_run"])
    trial = directory / CONTROL
    run_id = read_json(directory / "resolved-config.json")["identity"]
    history = read_json(trial / "history.json")
    report = read_json(trial / "result.json")
    epochs = {}
    for path in sorted((trial / "states").glob("*.pt")):
        wrapped = torch.load(path, map_location="meta", weights_only=True)
        state = wrapped["state"]
        epoch = state["next_epoch"] - 1
        if epoch not in EPOCHS:
            continue
        if (wrapped["identity"] != run_id or state["config"] != report["hyperparameters"]
                or state["history"] != history[:epoch + 1] or state["history"][-1]["epoch"] != epoch):
            raise ValueError(f"Original control state differs from its recorded history at epoch {epoch}")
        sha = digest(path)
        if epoch in epochs and epochs[epoch]["sha256"] != sha:
            raise ValueError(f"Conflicting original control states at epoch {epoch}")
        epochs[epoch] = dict(path=str(path), sha256=sha)
    if set(epochs) != set(EPOCHS):
        raise ValueError("The original 2k run is missing a predeclared evaluation epoch")
    return {str(epoch): epochs[epoch] for epoch in EPOCHS}


def select_epoch(screens, reference):
    if tuple(sorted(screens)) != EPOCHS:
        raise ValueError("Selection requires exactly the five predeclared epochs")
    records = []
    for epoch in EPOCHS:
        screen = screens[epoch]
        conditions = gate(screen, reference)
        guards = all(conditions[k] for k in ("early_cost", "middle_cost", "late_hit_floor"))
        records.append(dict(epoch=epoch, screen=screen, conditions=conditions, phase_guards=guards))
    guarded = [item for item in records if item["phase_guards"]]
    rank = lambda item: (item["screen"]["R"], item["epoch"])
    selected = min(guarded, key=rank) if guarded else None
    return dict(epochs=records, selected_epoch=selected["epoch"] if selected else None,
                lowest_R_epoch=min(records, key=rank)["epoch"],
                eligible=bool(selected and all(selected["conditions"].values())))


def panel_measurements(base_rows, base_predictions, alternatives):
    """Align every probability by action name before comparing presentations."""
    size = len(base_rows)
    if not size or len(base_predictions) != size or set(alternatives) != {"reverse", "cycle"}:
        raise ValueError("Order panel lacks a required set of predictions")
    views = {"normal": (base_rows, base_predictions), **alternatives}
    report, detail = {}, [dict(episode_seed=row["episode_seed"], ply=row["ply"], stage=row["stage"],
                               canonical_actions=list(row["valid_moves"]), views={}) for row in base_rows]
    for order, (rows, predictions) in views.items():
        if len(rows) != size or len(predictions) != size:
            raise ValueError("Order panel predictions have different lengths")
        groups = {}
        for i, (base, original, row, pred) in enumerate(zip(base_rows, base_predictions, rows, predictions, strict=True)):
            canonical = base["valid_moves"]
            ordered = row["valid_moves"]
            expected = {"normal": canonical, "reverse": canonical[::-1], "cycle": canonical[1:] + canonical[:1]}
            if (ordered != expected[order] or len(set(canonical)) != 4 or set(canonical) != set(DIRS)
                    or row["board"] != base["board"] or row["episode_seed"] != base["episode_seed"]
                    or row["ply"] != base["ply"] or row["action_values"] != base["action_values"]
                    or set(row["best_actions"]) != set(base["best_actions"])):
                raise ValueError("Mismatched source board, action order or teacher label in order panel")
            probabilities = dict(zip(ordered, pred["probabilities"], strict=True))
            original_p = dict(zip(canonical, original["probabilities"], strict=True))
            chosen = pred["predicted"]
            if (chosen != max(ordered, key=probabilities.get) or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)
                    or any(not 0 <= v <= 1 for v in probabilities.values())):
                raise ValueError("Invalid per-direction probabilities in order panel")
            cost = action_costs(base)[canonical.index(chosen)]
            flipped = chosen != original["predicted"]
            tv = .5 * sum(abs(probabilities[a] - original_p[a]) for a in canonical)
            hit = chosen in base["best_actions"]
            detail[i]["views"][order] = dict(order=ordered, probabilities=probabilities, chosen=chosen,
                                            flip=flipped, teacher_hit=hit, cost=cost, total_variation=tv)
            for key in ("all", base["stage"]):
                group = groups.setdefault(key, dict(n=0, flips=0, hits=0, cost=0., tv=0., directions=Counter()))
                group["n"] += 1
                group["flips"] += int(flipped)
                group["hits"] += int(hit)
                group["cost"] += cost
                group["tv"] += tv
                group["directions"][chosen] += 1
        report[order] = {key: dict(n=g["n"], flips=g["flips"], flip_rate=g["flips"]/g["n"],
            teacher_hits=g["hits"], mean_cost=g["cost"]/g["n"], mean_total_variation=g["tv"]/g["n"],
            direction_counts={move: g["directions"][move] for move in DIRS}) for key, g in groups.items()}
    return report, detail


def screen_head(head, rows, features):
    from .improve_fit import predict

    predictions = predict(head, rows, features)
    return screen_metrics(rows, predictions), predictions


def incumbent(reference_results, candidates):
    """Only complete, identical sets of 100 seeds can replace the incumbent; ties retain it."""
    baseline = reference_results[CONTROL]
    seeds = [row["seed"] for row in baseline]
    if len(seeds) != 100 or len(set(seeds)) != 100:
        raise ValueError("Expected the incumbent's 100 development seeds")
    leader = CONTROL
    vectors = {}
    expected_seeds = set(seeds)
    for arm, rows in reference_results.items():
        if len(rows) != 100 or {row["seed"] for row in rows} != expected_seeds:
            raise ValueError("Reference arms do not cover the same 100 development seeds")
        vectors[arm] = score_vector(rows)
    if vectors[leader] != max(vectors.values()):
        raise ValueError("The recorded 2k incumbent does not match the verified full-development ranking")
    for arm, games in candidates:
        if not games or games["candidate_games"] != 100:
            continue
        own = games["results"][arm]
        if (games["stage"] != "full_100" or len(own) != 100
                or {row["seed"] for row in own} != expected_seeds):
            raise ValueError("Full-development challenger does not match the sealed 100 seeds")
        vectors[arm] = score_vector(own)
        if vectors[arm] > vectors[leader]:
            leader = arm
    return dict(previous=CONTROL, selected=leader, vectors=vectors, target="development_100",
                tie_keeps_incumbent=True)

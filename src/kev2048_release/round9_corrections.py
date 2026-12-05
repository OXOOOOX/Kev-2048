"""Pair correction outcomes on the sealed development boards."""

import math

from .game import flatten, legal
from .improve_fit import SCREEN_WEIGHTS, STAGES, action_costs
from .prepared_data import _values_hash, label_values, stage_for


def _pick(prediction, moves, best, exact):
    probabilities = prediction["probabilities"]
    if ("valid_moves" in prediction and prediction["valid_moves"] != moves
            or len(probabilities) != len(moves)
            or any(type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1
                   for value in probabilities)
            or not math.isclose(math.fsum(probabilities), 1, rel_tol=0, abs_tol=1e-5)):
        raise ValueError("prediction options or probabilities are invalid")
    choice = moves[max(range(len(moves)), key=probabilities.__getitem__)]
    hit = choice in best
    if (prediction["predicted"] != choice
            or ("best_hit" in prediction and prediction["best_hit"] is not hit)
            or ("exact_hit" in prediction and prediction["exact_hit"] is not (choice == exact))):
        raise ValueError("prediction argmax or teacher-label flags disagree")
    return choice


def _board(index, row, baseline, candidate):
    state = flatten(row["board"])
    moves = row["valid_moves"]
    values = row["action_values"]
    best, ties, epsilon = label_values(values)
    source = row["source_action"]
    if (row["split"] != "dev" or row["stage"] != stage_for(state) or row["stage"] not in STAGES
            or len(moves) < 2 or moves != legal(state) or set(values) != set(moves) or source not in moves
            or row["action"] != best or row["best_actions"] != ties
            or not math.isclose(row["tie_epsilon"], epsilon, rel_tol=0, abs_tol=1e-9)
            or row["source_best_hit"] is not (source in ties)
            or ("teacher_identity" in row and row["teacher_identity"]["values_sha256"] != _values_hash(values))):
        raise ValueError("development board order, recorded source move or teacher labels disagree")
    costs = dict(zip(moves, action_costs(row), strict=True))
    choices = {
        "source": source,
        "baseline": _pick(baseline, moves, ties, best),
        "candidate": _pick(candidate, moves, ties, best),
    }
    return dict(index=index, episode_seed=row["episode_seed"], ply=row["ply"], stage=row["stage"],
                source_policy=row["source_policy"], valid_moves=moves, teacher_action=best, best_actions=ties,
                **{arm: dict(action=action, hit=action in ties, normalized_cost=costs[action])
                   for arm, action in choices.items()})


def _metrics(boards, arm):
    hits = sum(board[arm]["hit"] for board in boards)
    n = len(boards)
    return dict(n=n, hits=hits, wrong=n - hits, hit_rate=hits / n,
                mean_normalized_cost=math.fsum(board[arm]["normalized_cost"] for board in boards) / n)


def _corrections(boards, arm):
    result = _metrics(boards, arm)
    corrected = sum(not board["source"]["hit"] and board[arm]["hit"] for board in boards)
    introduced = sum(board["source"]["hit"] and not board[arm]["hit"] for board in boards)
    return dict(**result, corrected=corrected, introduced_errors=introduced, net_corrections=corrected - introduced)


def _paired(boards):
    hit = dict(improved=0, worsened=0, unchanged=0, both_hit=0, both_wrong=0)
    cost = dict(improved=0, worsened=0, unchanged=0)
    for board in boards:
        baseline, candidate = board["baseline"], board["candidate"]
        if candidate["hit"] == baseline["hit"]:
            hit["unchanged"] += 1
            hit["both_hit" if baseline["hit"] else "both_wrong"] += 1
        else:
            hit["improved" if candidate["hit"] else "worsened"] += 1
        difference = candidate["normalized_cost"] - baseline["normalized_cost"]
        cost["improved" if difference < 0 else "worsened" if difference > 0 else "unchanged"] += 1
    return dict(n=len(boards), indices=[board["index"] for board in boards], hit=hit, cost=cost)


def _development(boards, arm):
    stages = {}
    for stage in STAGES:
        subset = [board for board in boards if board["stage"] == stage]
        if not subset:
            raise ValueError(f"Development set lacks {stage} boards")
        stages[stage] = _metrics(subset, arm)
    weighted = sum(weight * stages[stage]["mean_normalized_cost"]
                   for stage, weight in zip(STAGES, SCREEN_WEIGHTS, strict=True))
    return dict(**_metrics(boards, arm), R=weighted, stages=stages)


def compare(rows, baseline_predictions, candidate_predictions):
    """Compare two heads and both models' corrections of the same official moves."""
    if len(rows) != 2000 or len(baseline_predictions) != len(rows) or len(candidate_predictions) != len(rows):
        raise ValueError("Expected two predictions for every one of the fixed 2,000 development boards")
    boards = []
    for index, (row, baseline, candidate) in enumerate(zip(rows, baseline_predictions, candidate_predictions, strict=True)):
        try:
            boards.append(_board(index, row, baseline, candidate))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid development board or prediction at index {index}: {error}") from error
    panel = [board for board in boards if board["source_policy"] == "official"]
    if len(panel) != 400:
        raise ValueError("Expected the fixed 400-board official-policy correction panel")
    original_wrong = [board for board in panel if not board["source"]["hit"]]
    original_correct = [board for board in panel if board["source"]["hit"]]
    return dict(
        schema_version=1,
        official_panel=dict(n=len(panel), source=_metrics(panel, "source"),
                            baseline=_corrections(panel, "baseline"), candidate=_corrections(panel, "candidate"),
                            paired=dict(source_wrong=_paired(original_wrong), source_correct=_paired(original_correct)),
                            boards=panel),
        development=dict(n=len(boards), stage_weights=dict(zip(STAGES, SCREEN_WEIGHTS, strict=True)),
                         baseline=_development(boards, "baseline"), candidate=_development(boards, "candidate")),
    )

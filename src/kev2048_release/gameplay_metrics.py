"""Dependency-free statistics for fixed-seed 2048 gameplay comparisons.

This module deliberately consumes completed episode summaries rather than model
objects.  It is therefore safe to use from a report generator after a run has
been interrupted, while paired comparisons still require the same seed set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import random
from statistics import mean, median
from typing import Any


_STOPS = frozenset(("target", "terminal", "capped"))
_TILES = (512, 1024, 2048)
_Z95 = 1.959963984540054
_DESCRIPTION = "Descriptive fixed-seed development evaluation; not final 500-seed acceptance."


def _number(value: Any, name: str, *, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not isinstance(value, int):
        if float(value).is_integer():
            return int(value)
        raise ValueError(f"{name} must be an integer")
    return value


def _validate_episode(episode: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(episode, Mapping):
        raise ValueError(f"episode {index} must be a mapping")
    missing = [name for name in ("seed", "score", "max_tile", "turn", "stop") if name not in episode]
    if missing:
        raise ValueError(f"episode {index} is incomplete; missing {', '.join(missing)}")
    seed = episode["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"episode {index}.seed must be an integer")
    score = _number(episode["score"], f"episode {index}.score")
    turn = _number(episode["turn"], f"episode {index}.turn", integer=True)
    max_tile = _number(episode["max_tile"], f"episode {index}.max_tile", integer=True)
    if score < 0 or turn < 0 or max_tile < 0:
        raise ValueError(f"episode {index} has a negative score, turn, or max tile")
    if episode["stop"] not in _STOPS:
        raise ValueError(f"episode {index}.stop must be target, terminal, or capped")
    stop = episode["stop"]
    # The preparation runner checks target before terminal/cap.  Keep that
    # precedence here so a malformed or truncated result cannot count as a win.
    if stop == "target" and max_tile < 2048:
        raise ValueError(f"episode {index} target stop has max_tile below 2048")
    if stop in ("terminal", "capped") and max_tile >= 2048:
        raise ValueError(f"episode {index} {stop} stop contains a reached 2048 target")
    return dict(episode, seed=seed, score=score, max_tile=max_tile, turn=turn, stop=stop)


def _validated(episodes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(episodes, (str, bytes)) or not isinstance(episodes, Sequence):
        raise ValueError("episodes must be a sequence of episode mappings")
    validated = [_validate_episode(item, index) for index, item in enumerate(episodes)]
    seeds = [item["seed"] for item in validated]
    if len(set(seeds)) != len(seeds):
        raise ValueError("episode seeds must be unique within an arm")
    return validated


def wilson95(successes: int, total: int) -> dict[str, float | int]:
    """Return a two-sided 95% Wilson interval, including the count and rate."""
    if not isinstance(successes, int) or not isinstance(total, int) or total < 0:
        raise ValueError("successes and total must be nonnegative integers")
    if successes < 0 or successes > total:
        raise ValueError("successes must be between zero and total")
    if total == 0:
        return {"count": 0, "n": 0, "rate": 0.0, "lower": 0.0, "upper": 0.0}
    p = successes / total
    z2 = _Z95 * _Z95
    denominator = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denominator
    radius = _Z95 * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total)) / denominator
    lower = 0.0 if successes == 0 else max(0.0, center - radius)
    upper = 1.0 if successes == total else min(1.0, center + radius)
    return {"count": successes, "n": total, "rate": p, "lower": lower, "upper": upper}


def _quantile(values: Sequence[float], probability: float) -> float:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    left = math.floor(position)
    right = math.ceil(position)
    if left == right:
        return ordered[left]
    fraction = position - left
    return ordered[left] + fraction * (ordered[right] - ordered[left])


def _threshold(episodes: Sequence[Mapping[str, Any]], tile: int) -> dict[str, float | int]:
    return wilson95(sum(item["max_tile"] >= tile for item in episodes), len(episodes))


def aggregate(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate one arm's completed (or currently available) episodes.

    Rates and intervals are zero-valued for an empty partial run; the returned
    ``n`` makes that incompleteness explicit to callers and reports.
    """
    rows = _validated(episodes)
    scores = [float(item["score"]) for item in rows]
    turns = [int(item["turn"]) for item in rows]
    thresholds = {str(tile): _threshold(rows, tile) for tile in _TILES}
    stop_counts = {stop: sum(item["stop"] == stop for item in rows) for stop in sorted(_STOPS)}
    result = {
        "description": _DESCRIPTION,
        "n": len(rows),
        "episodes": len(rows),
        "seeds": [item["seed"] for item in rows],
        "thresholds": thresholds,
        "tile_counts": {tile: thresholds[str(tile)]["count"] for tile in _TILES},
        "tile_rates": {tile: thresholds[str(tile)]["rate"] for tile in _TILES},
        "stop_counts": stop_counts,
        "scores": {
            "mean": mean(scores) if scores else 0.0,
            "median": median(scores) if scores else 0.0,
            "p10": _quantile(scores, .10),
            "min": min(scores) if scores else 0.0,
            "max": max(scores) if scores else 0.0,
        },
        "turns": {"mean": mean(turns) if turns else 0.0,
                  "median": median(turns) if turns else 0.0},
    }
    # Convenient scalar aliases keep reports simple while the nested form
    # retains the count, rate and Wilson interval together.
    for tile in _TILES:
        result[f"{tile}_count"] = result["tile_counts"][tile]
        result[f"{tile}_rate"] = result["tile_rates"][tile]
        result[f"{tile}_wilson95"] = result["thresholds"][str(tile)]
    result["successes"] = result["2048_count"]
    result["success_rate"] = result["2048_rate"]
    result["success_wilson95"] = result["2048_wilson95"]
    result["score_mean"] = result["scores"]["mean"]
    result["score_median"] = result["scores"]["median"]
    result["score_p10"] = result["scores"]["p10"]
    result["turn_mean"] = result["turns"]["mean"]
    return result


def _episode_map(episodes: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    rows = _validated(episodes)
    return {row["seed"]: row for row in rows}


def _require_paired(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    left, right = _episode_map(baseline), _episode_map(candidate)
    if set(left) != set(right):
        raise ValueError("paired comparison requires identical seed sets")
    return left, right


def _exact_mcnemar(candidate_only: int, baseline_only: int) -> float:
    discordant = candidate_only + baseline_only
    if discordant == 0:
        return 1.0
    # P[X <= k] for X ~ Binomial(n, 1/2), evaluated exactly as integers.
    denominator = 2 ** discordant
    lower_numerator = sum(math.comb(discordant, i) for i in range(candidate_only + 1))
    upper_numerator = sum(math.comb(discordant, i) for i in range(candidate_only, discordant + 1))
    return min(1.0, 2.0 * min(lower_numerator, upper_numerator) / denominator)


def _bootstrap_mean_ci(differences: Sequence[float], samples: int, seed: int) -> dict[str, Any]:
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("bootstrap seed must be an integer")
    if not differences:
        return {"lower": 0.0, "upper": 0.0, "samples": samples, "seed": seed}
    rng = random.Random(seed)
    n = len(differences)
    values = [mean(differences[rng.randrange(n)] for _ in range(n)) for _ in range(samples)]
    return {"lower": _quantile(values, .025), "upper": _quantile(values, .975),
            "samples": samples, "seed": seed}


def compare(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]],
            bootstrap_samples: int = 5000, seed: int = 96729100) -> dict[str, Any]:
    """Compare two arms on exactly the same random seeds."""
    left, right = _require_paired(baseline, candidate)
    seeds = sorted(left)
    baseline_aggregate, candidate_aggregate = aggregate(list(left.values())), aggregate(list(right.values()))
    candidate_only = baseline_only = both = neither = 0
    score_differences = []
    for episode_seed in seeds:
        baseline_success = left[episode_seed]["max_tile"] >= 2048
        candidate_success = right[episode_seed]["max_tile"] >= 2048
        if candidate_success and baseline_success:
            both += 1
        elif candidate_success:
            candidate_only += 1
        elif baseline_success:
            baseline_only += 1
        else:
            neither += 1
        score_differences.append(float(right[episode_seed]["score"]) - float(left[episode_seed]["score"]))
    n = len(seeds)
    delta = (candidate_aggregate["success_rate"] - baseline_aggregate["success_rate"])
    positive = sum(value > 0 for value in score_differences)
    negative = sum(value < 0 for value in score_differences)
    equal = n - positive - negative
    bootstrap = _bootstrap_mean_ci(score_differences, bootstrap_samples, seed)
    result = {
        "description": _DESCRIPTION,
        "n": n,
        "seeds": seeds,
        "baseline": baseline_aggregate,
        "candidate": candidate_aggregate,
        "success_delta": delta,
        "success_delta_pp": delta * 100.0,
        "candidate_only": candidate_only,
        "baseline_only": baseline_only,
        "both": both,
        "neither": neither,
        "mcnemar_exact_two_sided_p": _exact_mcnemar(candidate_only, baseline_only),
        "score_difference": {
            "mean": mean(score_differences) if score_differences else 0.0,
            "median": median(score_differences) if score_differences else 0.0,
            "p10": _quantile(score_differences, .10),
            "positive": positive,
            "negative": negative,
            "equal": equal,
            "bootstrap_mean_ci95": bootstrap,
        },
        "score_diff_mean": mean(score_differences) if score_differences else 0.0,
        "score_diff_median": median(score_differences) if score_differences else 0.0,
        "score_diff_positive": positive,
        "score_diff_negative": negative,
        "score_diff_equal": equal,
        "bootstrap_mean_diff_ci95": bootstrap,
    }
    return result


def rank(arms: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """Return arm IDs in the prescribed descending gameplay order."""
    if not isinstance(arms, Mapping) or not arms:
        return []
    validated = {str(name): _validated(episodes) for name, episodes in arms.items()}
    seed_sets = {frozenset(row["seed"] for row in rows) for rows in validated.values()}
    if len(seed_sets) != 1:
        raise ValueError("ranking requires identical seed sets across arms")
    aggregates = {name: aggregate(rows) for name, rows in validated.items()}
    return sorted(aggregates, key=lambda name: (
        -aggregates[name]["2048_count"], -aggregates[name]["1024_count"],
        -aggregates[name]["512_count"], -aggregates[name]["score_median"], name))


def summarize(arms: Mapping[str, Sequence[Mapping[str, Any]]], baseline: str = "official",
              bootstrap_samples: int = 5000, seed: int = 96729100) -> dict[str, Any]:
    """Build a report with arm aggregates, ranking, and paired comparisons."""
    if not isinstance(arms, Mapping) or not arms:
        raise ValueError("arms must be a non-empty mapping")
    if baseline not in arms:
        raise ValueError(f"baseline arm {baseline!r} is missing")
    aggregates = {str(name): aggregate(episodes) for name, episodes in arms.items()}
    ordered = rank(arms)
    comparisons = {
        str(name): compare(arms[baseline], episodes, bootstrap_samples, seed)
        for name, episodes in arms.items() if name != baseline
    }
    return {"description": _DESCRIPTION, "baseline": baseline,
            "arms": aggregates, "ranking": ordered, "comparisons": comparisons}


__all__ = ["aggregate", "compare", "rank", "summarize", "wilson95"]

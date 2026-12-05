"""Paired reach-rate changes along the nested training-size ladder."""

from statistics import median

from .gameplay_metrics import wilson95


SIZES = (1000, 2000, 4000, 6000, 8000)
STAGES = (10, 30, 100)
TILES = (64, 128, 256, 512, 1024, 2048)
B18 = "head8000-b18"
GATES = {"10": {"min_128": 8, "min_256": 4},
         "30": {"min_128": 26, "min_256": 15},
         "100": {"min_128": 80, "min_256": 51}}


def arm_id(size):
    return f"scale-{size}"


def ordered_prefix(rows, seeds):
    """A larger seed set may contribute to a smaller stage on the identical prefix."""
    lookup = {r["seed"]: r for r in rows}
    if len(lookup) != len(rows) or set(seeds[:len(rows)]) != set(lookup):
        raise ValueError("Development episodes must cover the fixed prefix without duplicates")
    return [lookup[seed] for seed in seeds[:len(rows)]]


def thresholds(rows):
    return {str(tile): wilson95(sum(r["max_tile"] >= tile for r in rows), len(rows)) for tile in TILES}


def summary(rows):
    return dict(n=len(rows), reach=thresholds(rows), median_score=median(r["score"] for r in rows))


def passes(rows):
    rule = GATES[str(len(rows))]
    return all(sum(r["max_tile"] >= tile for r in rows) >= rule[f"min_{tile}"] for tile in (128, 256))


def paired_change(previous, current, boards_added, tile):
    if (boards_added <= 0 or not previous or len(current) != len(previous)
            or [r["seed"] for r in previous] != [r["seed"] for r in current]):
        raise ValueError("A growth interval needs a larger training set and identical ordered seeds")
    gained, lost = [], []
    before = after = 0
    for left, right in zip(previous, current, strict=True):
        old = left["max_tile"] >= tile
        new = right["max_tile"] >= tile
        before += old
        after += new
        if new and not old:
            gained.append(right["seed"])
        if old and not new:
            lost.append(right["seed"])
    pp = 100 * (after - before) / len(previous)
    return dict(n=len(previous), previous_hits=before, current_hits=after, change_pp=pp,
                change_pp_per_1000=pp * 1000 / boards_added,
                relative_growth_percent=100 * (after - before) / before if before else None,
                gained_seeds=gained, lost_seeds=lost)


def growth_report(results, references, seeds):
    """Each stage has its own denominator. Only adjacent ladder sizes get marginal changes."""
    if len(seeds) != 100 or len(set(seeds)) != 100:
        raise ValueError("The development seed list must have exactly 100 unique seeds")
    arms = {s: ordered_prefix(results[arm_id(s)], seeds) for s in SIZES}
    baselines = {key: ordered_prefix(rows, seeds) for key, rows in references.items()}
    if (set(baselines) != {"official", "lr8e-5-kl003", "lr8e-5-kl015", B18}
            or any(len(rows) != (30 if arm == B18 else 100) for arm, rows in baselines.items())):
        raise ValueError("Expected the sealed 30-game B18 and three original 100-game references")
    for size, rows in arms.items():
        if (len(rows) not in STAGES or (len(rows) > 10) != passes(rows[:10])
                or (len(rows) >= 30 and (len(rows) == 100) != passes(rows[:30]))):
            raise ValueError(f"Completed game counts disagree with the preregistered gates at {size}")
    stages = {}
    for n in STAGES:
        eligible = {s: rows[:n] for s, rows in arms.items() if len(rows) >= n}
        if not eligible:
            continue
        gains = []
        for a, b in zip(SIZES, SIZES[1:]):
            if a in eligible and b in eligible:
                gains.append(dict(from_rows=a, to_rows=b, boards_added=b-a,
                                  reach={str(t): paired_change(eligible[a], eligible[b], b-a, t)
                                         for t in (128, 256, 512)}))
        stages[str(n)] = dict(seeds=seeds[:n], all_five=len(eligible) == len(SIZES),
                              sizes={str(s): summary(v) for s, v in eligible.items()},
                              references={key: summary(rows[:n]) for key, rows in baselines.items() if len(rows) >= n},
                              adjacent_growth=gains)
    achieved = [s for s, rows in arms.items() if len(rows) == 100 and passes(rows)]
    return dict(primary_tile=256, companion_tile=128, gates=GATES, stages=stages,
                sizes_meeting_100_game_target=achieved, fixed_development_seeds=True, final_test_seeds_used=0)

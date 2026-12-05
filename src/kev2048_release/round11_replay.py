"""Replay and summarize the round-11 teacher gameplay batches.

This is intentionally a CPU-only audit.  It never imports a model or performs
inference: every move, spawn, score and recorded argmax is checked against the
independent :mod:`kev2048_release.game` implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

from .game import Game, legal, nested


OLD_SEEDS = tuple(range(2711239100, 2711239110))
NEW_SEEDS = tuple(range(2711239110, 2711239130))
THRESHOLDS = (64, 128, 256, 512, 1024)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _stop_reason(game: Game, cap: int) -> str | None:
    if max(game.state) >= 2048:
        return "target"
    if not legal(game.state):
        return "terminal"
    if game.turn >= cap:
        return "capped"
    return None


def _argmax(probabilities: dict[str, Any], moves: list[str]) -> str:
    if set(probabilities) != set(moves):
        raise ValueError("probability keys differ from legal moves")
    values = []
    for move in moves:
        value = probabilities[move]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("probabilities must be finite nonnegative numbers")
        values.append(float(value))
    if not values or abs(sum(values) - 1.0) > 2e-5:
        raise ValueError("probabilities must sum to one")
    return max(moves, key=lambda move: float(probabilities[move]))


def replay_episode(folder: Path, expected_seed: int, expected_arm: str) -> dict[str, Any]:
    """Replay one completed episode and return a normalized summary."""
    result_path, moves_path = folder / "result.json", folder / "moves.jsonl"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("seed") != expected_seed or result.get("arm") != expected_arm:
        raise ValueError(f"episode identity mismatch: {folder}")
    run_identity = result.get("run_identity")
    head_sha256 = result.get("checkpoint_head_sha256")
    if not isinstance(run_identity, str) or not run_identity:
        raise ValueError(f"missing episode run identity: {folder}")
    if (not isinstance(head_sha256, str) or len(head_sha256) != 64
            or any(char not in "0123456789abcdef" for char in head_sha256.lower())):
        raise ValueError(f"invalid episode checkpoint head hash: {folder}")
    if result.get("moves_sha256") != _digest(moves_path):
        raise ValueError(f"moves checksum mismatch: {folder}")
    cap = result.get("cap")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(f"invalid cap: {folder}")
    rows = _read_jsonl(moves_path)
    if not rows:
        raise ValueError(f"empty moves file: {folder}")
    game = Game.seeded(expected_seed)
    opening = nested(game.state)
    argmax_checks = 0
    for index, row in enumerate(rows, start=1):
        if row.get("seed") != expected_seed or row.get("turn") != index:
            raise ValueError(f"turn/seed mismatch at {folder} turn {index}")
        before = nested(game.state)
        moves = legal(game.state)
        if row.get("before") != before or row.get("legal_moves") != moves:
            raise ValueError(f"board or legal-move mismatch at {folder} turn {index}")
        if row.get("action") not in moves:
            raise ValueError(f"illegal action at {folder} turn {index}")
        if "probabilities" not in row:
            raise ValueError(f"missing probabilities at {folder} turn {index}")
        if _argmax(row["probabilities"], moves) != row["action"]:
            raise ValueError(f"recorded action is not argmax at {folder} turn {index}")
        argmax_checks += 1
        gained, spawn = game.step(row["action"])
        expected = {
            "after": nested(game.state), "gained": gained, "spawn": spawn,
            "score": game.score, "max_tile": max(game.state),
        }
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f"{key} mismatch at {folder} turn {index}")
        expected_stop = _stop_reason(game, cap)
        if row.get("stop") != expected_stop:
            raise ValueError(f"stop mismatch at {folder} turn {index}")
        if expected_stop is not None and index != len(rows):
            raise ValueError(f"moves continue after stop at {folder} turn {index}")
    stop = _stop_reason(game, cap)
    for key, value in (("turn", game.turn), ("score", game.score),
                       ("max_tile", max(game.state)), ("stop", stop)):
        if result.get(key) != value:
            raise ValueError(f"result {key} mismatch: {folder}")
    if stop is None:
        raise ValueError(f"episode is incomplete: {folder}")
    return {
        "seed": expected_seed, "score": game.score, "max_tile": max(game.state),
        "turn": game.turn, "stop": stop, "opening": opening,
        "run_identity": run_identity, "checkpoint_head_sha256": head_sha256,
        "argmax_checks": argmax_checks, "moves": len(rows),
        "result_sha256": _digest(result_path), "moves_sha256": _digest(moves_path),
    }


def _load_batch(root: Path, expected_seeds: tuple[int, ...]) -> dict[str, list[dict[str, Any]]]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    arms = sorted(path.name for path in root.iterdir() if path.is_dir())
    if len(arms) != 2:
        raise ValueError(f"expected exactly two arms under {root}, found {arms}")
    loaded = {}
    for arm in arms:
        rows = []
        for seed in expected_seeds:
            folder = root / arm / str(seed)
            rows.append(replay_episode(folder, seed, arm))
        loaded[arm] = rows
    openings = {row["seed"]: row["opening"] for rows in loaded.values() for row in rows}
    for seed in expected_seeds:
        boards = [next(row["opening"] for row in rows if row["seed"] == seed) for rows in loaded.values()]
        if any(board != boards[0] for board in boards[1:]):
            raise ValueError(f"arms do not share the same opening for seed {seed}")
    return loaded


def _manifest_results(manifest: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    """Return the manifest result rows for one arm in the locked schema."""
    results = manifest.get("results")
    if not isinstance(results, dict) or arm not in results or not isinstance(results[arm], list):
        raise ValueError(f"result manifest has no result rows for arm {arm!r}")
    rows = results[arm]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"result manifest has malformed rows for arm {arm!r}")
    return rows


def _episode_manifest_sha(manifest: dict[str, Any], arm: str, seed: int) -> str:
    hashes = manifest.get("episode_sha256")
    if not isinstance(hashes, dict) or not isinstance(hashes.get(arm), dict):
        raise ValueError(f"result manifest has no episode_sha256 map for arm {arm!r}")
    value = hashes[arm].get(str(seed))
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"result manifest has no valid episode SHA for {arm}/{seed}")
    return value


def _batch_metadata(root: Path, loaded: dict[str, list[dict[str, Any]]],
                    expected_seeds: tuple[int, ...]) -> dict[str, Any]:
    """Validate the batch manifest/config against every replayed episode.

    The gameplay writer emits a result manifest and a resolved config beside the
    arm directories.  Both are part of the audit boundary: replaying a valid
    episode from the wrong arm or a different checkpoint must fail closed.
    """
    manifest_path = root / "result.json"
    config_path = root / "resolved-config.json"
    if not manifest_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"missing gameplay manifest/config under {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed" or (
            "complete" in manifest and manifest.get("complete") is not True):
        raise ValueError(f"gameplay result manifest is not complete: {manifest_path}")
    config_identity = config.get("identity")
    if not isinstance(config_identity, str) or not config_identity:
        raise ValueError(f"missing resolved-config identity: {config_path}")
    if manifest.get("identity") != config_identity:
        raise ValueError(f"manifest/config identity mismatch: {root}")
    config_arms = config.get("candidates")
    if not isinstance(config_arms, list) or sorted(config_arms) != sorted(loaded):
        raise ValueError(f"resolved-config arm set mismatch: {root}")
    checkpoints = config.get("checkpoint_files")
    if not isinstance(checkpoints, dict):
        raise ValueError(f"resolved-config has no checkpoint_files map: {root}")

    result_sha_verified = 0
    arm_metadata: dict[str, Any] = {}
    expected_seed_set = set(expected_seeds)
    for arm, rows in loaded.items():
        if arm not in checkpoints or not isinstance(checkpoints[arm], dict):
            raise ValueError(f"resolved-config has no checkpoint files for {arm!r}: {root}")
        files = checkpoints[arm]
        head_sha = files.get("head.pt")
        if not isinstance(head_sha, str) or len(head_sha) != 64:
            raise ValueError(f"missing checkpoint head SHA for {arm!r}: {root}")
        if any(not isinstance(value, str) or len(value) != 64 for value in files.values()):
            raise ValueError(f"invalid checkpoint file SHA for {arm!r}: {root}")
        manifest_rows = _manifest_results(manifest, arm)
        manifest_by_seed = {}
        for manifest_row in manifest_rows:
            seed = manifest_row.get("seed")
            if seed in manifest_by_seed:
                raise ValueError(f"duplicate manifest seed for {arm}/{seed}: {root}")
            manifest_by_seed[seed] = manifest_row
        if set(manifest_by_seed) != expected_seed_set:
            raise ValueError(f"manifest seed set mismatch for {arm!r}: {root}")
        identities = set()
        heads = set()
        for row in rows:
            seed = row["seed"]
            if row["run_identity"] != config_identity:
                raise ValueError(f"episode identity does not match resolved config: {root}/{arm}/{seed}")
            if row["checkpoint_head_sha256"] != head_sha:
                raise ValueError(f"episode head SHA does not match resolved config: {root}/{arm}/{seed}")
            identities.add(row["run_identity"])
            heads.add(row["checkpoint_head_sha256"])
            if _episode_manifest_sha(manifest, arm, seed) != row["result_sha256"]:
                raise ValueError(f"episode result SHA does not match result manifest: {root}/{arm}/{seed}")
            manifest_row = manifest_by_seed[seed]
            if manifest_row.get("arm") != arm:
                raise ValueError(f"manifest arm mismatch: {root}/{arm}/{seed}")
            for key, expected in (("run_identity", config_identity), ("checkpoint_head_sha256", head_sha)):
                if manifest_row.get(key) != expected:
                    raise ValueError(f"manifest {key} mismatch: {root}/{arm}/{seed}")
            result_sha_verified += 1
        arm_metadata[arm] = {
            "run_identity": next(iter(identities)),
            "checkpoint_head_sha256": next(iter(heads)),
            "checkpoint_files": files,
            "episode_count": len(rows),
        }
    return {
        "manifest_sha256": _digest(manifest_path),
        "resolved_config_sha256": _digest(config_path),
        "identity": config_identity,
        "arms": arm_metadata,
        "episode_sha256_verified": result_sha_verified,
    }


def _compare_batch_weights(first: dict[str, Any], second: dict[str, Any]) -> None:
    first_arms, second_arms = set(first["arms"]), set(second["arms"])
    if first_arms != second_arms:
        raise ValueError("first and validation batches do not have the same named arms")
    for arm in sorted(first_arms):
        if first["arms"][arm]["checkpoint_files"] != second["arms"][arm]["checkpoint_files"]:
            raise ValueError(f"checkpoint weights differ between batches for arm {arm!r}")
        if first["arms"][arm]["checkpoint_head_sha256"] != second["arms"][arm]["checkpoint_head_sha256"]:
            raise ValueError(f"checkpoint head differs between batches for arm {arm!r}")


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    left, right = math.floor(position), math.ceil(position)
    if left == right:
        return ordered[left]
    fraction = position - left
    return ordered[left] + fraction * (ordered[right] - ordered[left])


def _high_low(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    high = max(rows, key=lambda row: (row[key], -row["seed"]))
    low = min(rows, key=lambda row: (row[key], row["seed"]))
    return {"high": {"seed": high["seed"], "value": high[key]},
            "low": {"seed": low["seed"], "value": low[key]}}


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["score"]) for row in rows]
    return {
        "n": len(rows),
        "seeds": [row["seed"] for row in rows],
        "thresholds": {str(tile): {"count": sum(row["max_tile"] >= tile for row in rows),
                                    "rate": sum(row["max_tile"] >= tile for row in rows) / len(rows)}
                        for tile in THRESHOLDS},
        "scores": {"mean": mean(scores), "median": median(scores), "p10": _quantile(scores, .1)},
        "score_high_low": _high_low(rows, "score"),
        "tile_high_low": _high_low(rows, "max_tile"),
        "turn_mean": mean(row["turn"] for row in rows),
        "total_moves": sum(row["moves"] for row in rows),
        "argmax_checks": sum(row["argmax_checks"] for row in rows),
        "stops": {stop: sum(row["stop"] == stop for row in rows)
                  for stop in ("target", "terminal", "capped")},
    }


def _paired_256(left: list[dict[str, Any]], right: list[dict[str, Any]], left_name: str, right_name: str) -> dict[str, Any]:
    left_map, right_map = {row["seed"]: row for row in left}, {row["seed"]: row for row in right}
    if set(left_map) != set(right_map):
        raise ValueError("paired 256 comparison requires identical seeds")
    first_only = second_only = both = neither = 0
    differences = []
    score_first_higher = score_second_higher = score_ties = 0
    for seed in sorted(left_map):
        l, r = left_map[seed]["max_tile"] >= 256, right_map[seed]["max_tile"] >= 256
        if l and r:
            both += 1
        elif l:
            first_only += 1
        elif r:
            second_only += 1
        else:
            neither += 1
        difference = right_map[seed]["score"] - left_map[seed]["score"]
        differences.append(difference)
        if difference < 0:
            score_first_higher += 1
        elif difference > 0:
            score_second_higher += 1
        else:
            score_ties += 1
    return {
        "threshold": 256, "first_arm": left_name, "second_arm": right_name,
        "first_only": first_only, "second_only": second_only, "both": both, "neither": neither,
        "score_first_higher": score_first_higher,
        "score_second_higher": score_second_higher,
        "score_ties": score_ties,
        "score_difference_median": median(differences),
        "score_difference_second_minus_first": {"mean": mean(differences), "median": median(differences)},
    }


def _seed_audit(preparation_root: Path, old_seeds: tuple[int, ...], new_seeds: tuple[int, ...]) -> dict[str, Any]:
    historical = set()
    for path in (preparation_root / "dataset-v2" / "train.jsonl",
                 preparation_root / "dataset-v2" / "dev.jsonl"):
        if path.is_file():
            for row in _read_jsonl(path):
                if "episode_seed" in row:
                    historical.add(row["episode_seed"])
    plan = json.loads((preparation_root / "plan.json").read_text(encoding="utf-8"))
    plan_groups = plan.get("seeds")
    if not isinstance(plan_groups, dict):
        raise ValueError("preparation plan has no seed groups")
    plan_sets: dict[str, set[int]] = {}
    for name, values in plan_groups.items():
        if not isinstance(values, list) or any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise ValueError(f"invalid preparation seed group: {name}")
        if len(values) != len(set(values)):
            raise ValueError(f"duplicate seed inside preparation seed group: {name}")
        plan_sets[name] = set(values)
    final_seeds = plan_sets.get("final_test", set())
    old_set, new_set = set(old_seeds), set(new_seeds)
    cross_group_overlap = {}
    for left_name, left_values in plan_sets.items():
        for right_name, right_values in plan_sets.items():
            if left_name < right_name:
                overlap = sorted(left_values & right_values)
                if overlap:
                    cross_group_overlap[f"{left_name}|{right_name}"] = overlap
    new_plan_overlaps = {name: sorted(new_set & values) for name, values in plan_sets.items() if new_set & values}
    old_plan_overlaps = {name: sorted(old_set & values) for name, values in plan_sets.items() if old_set & values}
    return {
        "old_seeds": list(old_seeds), "new_seeds": list(new_seeds),
        "new_overlap_training_or_development": sorted(set(new_seeds) & historical),
        "new_overlap_reserved_final_500": sorted(set(new_seeds) & final_seeds),
        "plan_group_counts": {name: len(values) for name, values in plan_sets.items()},
        "plan_final_test_count": len(final_seeds),
        "plan_final_test_count_is_500": len(final_seeds) == 500,
        "plan_cross_group_overlaps": cross_group_overlap,
        "old_overlap_preparation_plan": old_plan_overlaps,
        "new_overlap_preparation_plan": new_plan_overlaps,
        "old_new_intersection": sorted(old_set & new_set),
        "old_new_disjoint": not bool(old_set & new_set),
        "old_reuse_explicitly_allowed": True,
        "passed": not (
            new_set & historical or new_set & final_seeds or new_plan_overlaps
            or cross_group_overlap or not (len(final_seeds) == 500)
            or old_set & new_set
        ),
    }


def build_report(old_root: Path, new_root: Path, preparation_root: Path) -> dict[str, Any]:
    old = _load_batch(old_root, OLD_SEEDS)
    new = _load_batch(new_root, NEW_SEEDS)
    old_names, new_names = sorted(old), sorted(new)
    if old_names != new_names:
        raise ValueError(f"first and validation batch arm names differ: {old_names} != {new_names}")
    old_metadata = _batch_metadata(old_root, old, OLD_SEEDS)
    new_metadata = _batch_metadata(new_root, new, NEW_SEEDS)
    _compare_batch_weights(old_metadata, new_metadata)
    audit = _seed_audit(preparation_root, OLD_SEEDS, NEW_SEEDS)
    if not audit["passed"]:
        raise ValueError("new seeds overlap historical training/development or reserved final seeds")
    pairs = [(name, name) for name in old_names]
    combined = {}
    for old_name, new_name in pairs:
        combined[new_name] = old[old_name] + new[new_name]
    paired = {
        "first_batch_10": _paired_256(old[old_names[0]], old[old_names[1]], old_names[0], old_names[1]),
        "validation_batch_20": _paired_256(new[new_names[0]], new[new_names[1]], new_names[0], new_names[1]),
        "combined_30": _paired_256(combined[new_names[0]], combined[new_names[1]], new_names[0], new_names[1]),
    }
    report = {
        "status": "completed", "schema_version": 1,
        "description": "CPU replay audit; the independent additional-20 batch and the descriptive combined-30 batch are reported separately.",
        "interpretation": {
            "additional_20_is_independent_reproduction": True,
            "combined_30_is_descriptive_only": True,
            "combined_30_not_final_acceptance": True,
        },
        "seed_audit": audit,
        "batches": {"first_batch_10": {name: _stats(rows) for name, rows in old.items()},
                    "validation_batch_20": {name: _stats(rows) for name, rows in new.items()},
                    "combined_30": {name: _stats(rows) for name, rows in combined.items()}},
        "paired_256": paired,
        "replay_checks": {
            "episodes": sum(len(rows) for rows in old.values()) + sum(len(rows) for rows in new.values()),
            "arms": len(old_names), "batches": 2,
            "all_moves_replayed": True, "all_argmax_checks_passed": True,
            "same_opening_per_seed": True,
            "episode_sha256_verified": old_metadata["episode_sha256_verified"] + new_metadata["episode_sha256_verified"],
        },
        "arm_mapping": [{"first_batch_arm": old_name, "validation_batch_arm": new_name}
                        for old_name, new_name in pairs],
        "batch_metadata": {"first_batch_10": old_metadata, "validation_batch_20": new_metadata},
        "source_roots": {"first_batch": str(old_root.resolve()), "validation_batch": str(new_root.resolve())},
    }
    return report


def _write_json_if_changed(path: Path, document: dict[str, Any]) -> bool:
    """Atomically write stable JSON, preserving mtime for identical reruns."""
    payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == payload:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("runs/round10-teacher-4k-20261123/gameplay"))
    parser.add_argument("--new-root", type=Path, default=Path("runs/round11-teacher-30-20261123/gameplay"))
    parser.add_argument("--preparation-root", type=Path, default=Path("runs/preparation-20261123"))
    parser.add_argument("--out", type=Path, default=Path("runs/round11-teacher-30-20261123/replay-check.json"))
    parser.add_argument("--old-only", action="store_true", help="Replay only the intentional old ten-game batch")
    args = parser.parse_args()
    if args.old_only:
        old = _load_batch(args.old_root, OLD_SEEDS)
        _batch_metadata(args.old_root, old, OLD_SEEDS)
        print(json.dumps({"status": "old_batch_verified", "arms": {name: _stats(rows) for name, rows in old.items()}},
                         ensure_ascii=False, indent=2))
        return 0
    report = build_report(args.old_root, args.new_root, args.preparation_root)
    changed = _write_json_if_changed(args.out, report)
    print(json.dumps({"status": report["status"], "out": str(args.out.resolve()),
                      "episodes": report["replay_checks"]["episodes"], "changed": changed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

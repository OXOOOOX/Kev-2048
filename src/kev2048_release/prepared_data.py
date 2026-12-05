"""Build and verify the replay-backed training/board-development datasets.

This module deliberately does not import the model runtime.  It consumes finished
episodes produced by :mod:`preparation`, and asks the pinned search teacher only
when an episode (for example an official Kev episode) has no teacher values.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterable

from .data import digest, read, write
from .game import d4, flatten, legal, nested
from .preparation import Budget, ROOT, load_plan, selected_teacher, verify_episode


POLICIES = ("teacher", "official", "stock", "perturbed")
STAGES = ("early", "middle", "late")
SCHEMA_VERSION = 1


class DatasetError(ValueError):
    """A malformed, incomplete, or unsafe preparation dataset."""


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


def _values_hash(values: dict[str, float]) -> str:
    return _json_hash({str(key): float(value) for key, value in values.items()})


def _atomic_json(path: Path, value: Any) -> None:
    """Write one cache/manifest object without exposing a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def stage_for(board: Iterable[int]) -> str | None:
    largest = max(board)
    if largest <= 64:
        return "early"
    if largest <= 256:
        return "middle"
    if largest <= 1024:
        return "late"
    return None


def label_values(values: dict[str, float], fraction: float = .01) -> tuple[str, list[str], float]:
    """Return the best action and a conservative near-tie set.

    The tolerance is one percent of the legal-action value range.  It is zero
    when all values tie, which correctly retains every legal action.
    """
    if len(values) < 2 or not all(isinstance(v, (int, float)) and math.isfinite(v)
                                  for v in values.values()):
        raise DatasetError("teacher values must contain at least two finite actions")
    best_value = max(values.values())
    lowest = min(values.values())
    tolerance = max(0.0, (best_value - lowest) * fraction)
    # DIRS order is used as a stable tie order without importing model code.
    order = ("up", "down", "left", "right")
    best = next(action for action in order if action in values and values[action] == best_value)
    ties = [action for action in order if action in values and best_value - values[action] <= tolerance]
    return best, ties, tolerance


def _episode_paths(run: Path, split: str | None = None) -> list[Path]:
    root = run / "episodes"
    if not root.is_dir():
        return []
    paths = sorted(root.glob("*/*/*/result.json"))
    return [p for p in paths if split is None or p.parts[-4] == split]


def _trace_rel(run: Path, moves: Path) -> str:
    return moves.resolve().relative_to(run.resolve()).as_posix()


def _validate_episode(path: Path, run: Path) -> dict[str, Any]:
    """Replay an episode and return its result, rows and trace identity."""
    try:
        result, rows = verify_episode(path)
    except Exception as error:  # add the trace to the error seen by the caller
        raise DatasetError(f"invalid episode {path}: {error}") from error
    moves = path / "moves.jsonl"
    return dict(result=result, rows=rows, path=path, episode_id=_trace_rel(run, moves),
                trace_rel=_trace_rel(run, moves), trace_sha256=digest(moves))


def _historical_canonicals() -> set[tuple[int, ...]]:
    keys: set[tuple[int, ...]] = set()
    root = ROOT / "data" / "stock_scale"
    for split in ("train", "dev"):
        path = root / (split + ".jsonl")
        if not path.exists():
            continue
        for row in read(path):
            try:
                keys.add(d4(flatten(row["board"])))
            except (KeyError, ValueError):
                raise DatasetError(f"malformed historical {path}")
    return keys


class _Labeler:
    """Lazy teacher labels and content-addressed per-board cache."""

    def __init__(self, run: Path, plan: dict[str, Any], depth: int | None = None,
                 dll_sha: str | None = None):
        self.run, self.plan = run, plan
        self.depth: int | None = depth
        self.teacher = None
        self.dll_sha = dll_sha
        self.cache = run / "labels"
        self.cache.mkdir(exist_ok=True)

    def _ensure_teacher(self):
        if self.teacher is not None:
            return
        # This is the one place that gates relabeling.  Existing teacher rows do
        # not need a DLL, which keeps verification and small fixtures model-free.
        if self.depth is None:
            self.depth = selected_teacher(self.run, self.plan)
        from .teacher import Teacher
        self.teacher = Teacher(self.plan["teacher_dir"], self.depth)
        self.dll_sha = self.teacher.manifest["dll_sha256"]

    def values(self, board: tuple[int, ...]) -> tuple[dict[str, float], dict[str, Any]]:
        self._ensure_teacher()
        assert self.depth is not None and self.dll_sha is not None and self.teacher is not None
        key_obj = dict(board=list(board), depth=self.depth, teacher_dll_sha256=self.dll_sha)
        key = _json_hash(key_obj)
        path = self.cache / (key + ".json")
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached.get("key") == key_obj and cached.get("key_sha256") == key:
                    values = {str(k): float(v) for k, v in cached["action_values"].items()}
                    if (set(values) == set(legal(board)) and all(math.isfinite(v) for v in values.values()) and
                            cached.get("payload_sha256") == _values_hash(values)):
                        return values, dict(cache_key=key, source="cache", depth=self.depth,
                                           teacher_dll_sha256=self.dll_sha,
                                           values_sha256=_values_hash(values))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        values = self.teacher.values(board)
        if set(values) != set(legal(board)):
            raise DatasetError("teacher returned an invalid legal-action set")
        _atomic_json(path, dict(schema_version=1, key=key_obj, key_sha256=key,
                                action_values=values, payload_sha256=_values_hash(values)))
        return values, dict(cache_key=key, source="teacher", depth=self.depth,
                            teacher_dll_sha256=self.dll_sha, values_sha256=_values_hash(values))


def _plan_budget(run: Path, seconds: float):
    budget_path = run / "budget.json"
    if not budget_path.exists():
        _atomic_json(budget_path, dict(elapsed_seconds=0.0, calibration_seconds=0.0, sessions=[]))
    return Budget(run, "labeling", seconds)


def _teacher_dll_identity(plan: dict[str, Any]) -> str:
    manifest_path = Path(plan["teacher_dir"]) / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return str(manifest["dll_sha256"])
    except FileNotFoundError:
        raise DatasetError("teacher manifest is missing")


def _episode_identity(episode: dict[str, Any], plan: dict[str, Any], depth: int,
                      dll_sha: str) -> None:
    path = episode["path"]
    result = episode["result"]
    split, policy = path.parts[-3], path.parts[-2]
    seed = int(result.get("seed", -1))
    if split not in ("train", "dev") or policy not in POLICIES:
        raise DatasetError(f"episode is outside train/dev source layout: {path}")
    if result.get("split") != split or result.get("source_policy") != policy:
        raise DatasetError(f"episode identity metadata disagrees with its path: {path}")
    allowed = set(plan["seeds"].get(f"{split}/{policy}", []))
    if seed not in allowed:
        raise DatasetError(f"episode seed is not reserved for {split}/{policy}: {seed}")
    if policy in ("teacher", "perturbed"):
        if int(result.get("teacher_depth", -1)) != depth or result.get("teacher_dll_sha256") != dll_sha:
            raise DatasetError(f"teacher identity mismatch: {path}")
    else:
        model_path = path.parent / "model.json"
        if not model_path.exists():
            raise DatasetError(f"model identity manifest missing: {model_path}")
        model = json.loads(model_path.read_text(encoding="utf-8"))
        if not result.get("model_sha256") or result.get("model_sha256") != model.get("sha256"):
            raise DatasetError(f"model identity mismatch: {path}")


def _candidate(episode: dict[str, Any], row: dict[str, Any], labeler: _Labeler,
               plan: dict[str, Any]) -> dict[str, Any] | None:
    board = flatten(row["before"])
    options = legal(board)
    stage = stage_for(board)
    if len(options) < 2 or stage is None:
        return None
    if row.get("action_values") is not None:
        values = {str(k): float(v) for k, v in row["action_values"].items()}
        label_identity = dict(source="trace", depth=episode["result"].get("teacher_depth"),
                              teacher_dll_sha256=episode["result"].get("teacher_dll_sha256"),
                              values_sha256=_values_hash(values))
    else:
        values, label_identity = labeler.values(board)
    if set(values) != set(options) or not all(math.isfinite(v) for v in values.values()):
        raise DatasetError(f"invalid action values in {episode['episode_id']} turn {row.get('turn')}")
    best, ties, tolerance = label_values(values, float(plan["targets"]["tie_range_fraction"]))
    ply = int(row["turn"]) - 1
    source_action = row.get("action")
    if source_action not in options:
        raise DatasetError(f"trace action is not legal in {episode['episode_id']} turn {row.get('turn')}")
    maximum, minimum = max(values.values()), min(values.values())
    regret = maximum - values[source_action]
    value_range = maximum - minimum
    return dict(board=[list(line) for line in row["before"]], valid_moves=options,
        action_values=values, action=best, best_actions=ties, tie_epsilon=tolerance,
        source_action=source_action, source_best_hit=source_action in ties,
        teacher_regret=regret,
        normalized_teacher_regret=(regret / value_range if value_range else 0.0),
        episode_seed=int(episode["result"]["seed"]), episode_id=episode["episode_id"],
        source_policy=episode["result"].get("source_policy", episode["path"].parts[-2]),
        split=episode["result"].get("split", episode["path"].parts[-3]), ply=ply,
        stage=stage, max_tile=max(board), empty_count=sum(v == 0 for v in board),
        crowded=sum(v == 0 for v in board) <= 4, trace_rel=episode["trace_rel"],
        trace_sha256=episode["trace_sha256"], d4_canonical=list(d4(board)),
        teacher_identity=label_identity)


def _sample_episode(episode: dict[str, Any], labeler: _Labeler, plan: dict[str, Any],
                    deadline: float | None = None) -> tuple[list[dict[str, Any]], str | None]:
    candidates: list[dict[str, Any]] = []
    # Select at most the per-episode cap from each phase before asking the
    # teacher for values.  This bounds relabeling to 60 boards per episode and
    # prevents a long early-game prefix from consuming all later phases.
    raw_by_stage: dict[str, list[dict[str, Any]]] = {stage: [] for stage in STAGES}
    late_by_band: dict[str, list[dict[str, Any]]] = {"512": [], "1024": []}
    for row in episode["rows"]:
        try:
            board = flatten(row["before"])
            stage = stage_for(board)
            if stage is not None and len(legal(board)) >= 2:
                raw_by_stage[stage].append(row)
                if stage == "late":
                    late_by_band["512" if max(board) <= 512 else "1024"].append(row)
        except (KeyError, ValueError):
            continue
    cap = int(plan["targets"]["per_episode_cap"])
    spacing = int(plan["targets"]["min_ply_spacing"])
    def spread(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        # First construct the maximum deterministic spacing-compliant sequence;
        # probing raw indices before enforcing spacing can throw away usable
        # capacity in long runs of consecutive plies.
        rows = sorted(rows, key=lambda item: int(item["turn"]))
        compliant: list[dict[str, Any]] = []
        last_ply: int | None = None
        for row in rows:
            ply = int(row["turn"]) - 1
            if last_ply is None or ply - last_ply >= spacing:
                compliant.append(row)
                last_ply = ply
        if len(compliant) <= limit:
            return compliant
        probes = [round(i * (len(compliant) - 1) / (limit - 1)) for i in range(limit)] if limit > 1 else [len(compliant) // 2]
        return [compliant[index] for index in probes]
    selected_raw: list[dict[str, Any]] = []
    selected_raw.extend(spread(raw_by_stage["early"], cap))
    selected_raw.extend(spread(raw_by_stage["middle"], cap))
    late_rows = sorted(raw_by_stage["late"], key=lambda item: int(item["turn"]))
    late_selected: list[dict[str, Any]] = []
    for band in ("1024", "512"):
        if late_by_band[band]:
            band_rows = sorted(late_by_band[band], key=lambda item: int(item["turn"]))
            probes = [len(band_rows) // 2] + list(range(len(band_rows)))
            for probe in probes:
                row = band_rows[probe]
                ply = int(row["turn"]) - 1
                if all(abs(ply - (int(existing["turn"]) - 1)) >= spacing for existing in late_selected):
                    late_selected.append(row)
                    break
    for row in spread(late_rows, cap):
        if len(late_selected) >= cap:
            break
        ply = int(row["turn"]) - 1
        if row in late_selected or any(abs(ply - (int(existing["turn"]) - 1)) < spacing for existing in late_selected):
            continue
        late_selected.append(row)
    selected_raw.extend(sorted(late_selected, key=lambda item: int(item["turn"]))[:cap])
    try:
        for row in selected_raw:
            if deadline is not None and time.time() >= deadline:
                return [], "budget"
            item = _candidate(episode, row, labeler, plan)
            if item is not None:
                candidates.append(item)
    except (DatasetError, RuntimeError, OSError) as error:
        return [], str(error)
    candidates.sort(key=lambda r: (r["ply"], tuple(r["d4_canonical"])))
    return candidates, None


def _largest_remainder(total: int, ratios: dict[str, float], order: Iterable[str]) -> dict[str, int]:
    order = list(order)
    raw = {key: total * value for key, value in ratios.items()}
    result = {key: int(value) for key, value in raw.items()}
    for key in sorted(order, key=lambda k: (-(raw[k] - result[k]), order.index(k))):
        if sum(result.values()) >= total:
            break
        result[key] += 1
    return result


class _Dinic:
    """Small integer max-flow implementation for source/episode/phase quotas."""

    def __init__(self, size: int):
        self.graph: list[list[list[int]]] = [[] for _ in range(size)]

    def add_edge(self, source: int, target: int, capacity: int) -> list[int]:
        forward = [target, int(capacity), len(self.graph[target]), int(capacity)]
        reverse = [source, 0, len(self.graph[source]), 0]
        self.graph[source].append(forward)
        self.graph[target].append(reverse)
        return forward

    def max_flow(self, source: int, sink: int) -> int:
        total = 0
        while True:
            level = [-1] * len(self.graph)
            level[source] = 0
            queue = deque([source])
            while queue:
                node = queue.popleft()
                for edge in self.graph[node]:
                    if edge[1] > 0 and level[edge[0]] < 0:
                        level[edge[0]] = level[node] + 1
                        queue.append(edge[0])
            if level[sink] < 0:
                return total
            cursor = [0] * len(self.graph)

            def send(node: int, amount: int) -> int:
                if node == sink:
                    return amount
                while cursor[node] < len(self.graph[node]):
                    edge = self.graph[node][cursor[node]]
                    if edge[1] > 0 and level[edge[0]] == level[node] + 1:
                        pushed = send(edge[0], min(amount, edge[1]))
                        if pushed:
                            edge[1] -= pushed
                            self.graph[edge[0]][edge[2]][1] += pushed
                            return pushed
                    cursor[node] += 1
                return 0

            while True:
                pushed = send(source, 10**9)
                if not pushed:
                    break
                total += pushed


def _flow_allocate(candidates: list[dict[str, Any]], target: int,
                   source_targets: dict[str, int], stage_targets: dict[str, int],
                   selected_counts: Counter[str], selected_plies: dict[str, list[int]],
                   used: set[tuple[int, ...]], plan: dict[str, Any],
                   rejected: set[tuple[str, int, tuple[int, ...]]]):
    """Allocate counts through policy -> episode -> episode-phase -> sink."""
    episode_cap = int(plan["targets"]["per_episode_cap"])
    spacing = int(plan["targets"]["min_ply_spacing"])
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    # One canonical board cannot contribute two rows to the same episode-phase.
    seen_group: set[tuple[str, str, str, tuple[int, ...]]] = set()
    for row in candidates:
        source, episode, stage = row.get("source_policy"), row.get("episode_id"), row.get("stage")
        if source not in source_targets or stage not in stage_targets:
            continue
        if source_targets[source] <= 0 or stage_targets[stage] <= 0:
            continue
        if selected_counts[episode] >= episode_cap or tuple(row["d4_canonical"]) in used:
            continue
        if any(abs(int(row["ply"]) - ply) < spacing for ply in selected_plies[episode]):
            continue
        key = (source, episode, stage)
        canonical = tuple(row["d4_canonical"])
        identity = (episode, int(row["ply"]), canonical)
        if identity in rejected or (key + (canonical,)) in seen_group:
            continue
        seen_group.add(key + (canonical,))
        grouped[key].append(row)
    if not grouped:
        return {}, {}, 0
    policies = sorted({key[0] for key in grouped})
    episodes = sorted({(key[0], key[1]) for key in grouped})
    groups = sorted(grouped)
    source_node, sink = 0, 1
    next_node = 2
    policy_nodes = {policy: next_node + index for index, policy in enumerate(policies)}
    next_node += len(policies)
    episode_nodes = {episode: next_node + index for index, episode in enumerate(episodes)}
    next_node += len(episodes)
    group_nodes = {group: next_node + index for index, group in enumerate(groups)}
    next_node += len(groups)
    stage_nodes = {stage: next_node + index for index, stage in enumerate(STAGES)}
    flow = _Dinic(next_node + len(STAGES))
    for policy in policies:
        flow.add_edge(source_node, policy_nodes[policy], source_targets[policy])
    episode_edges = {}
    group_edges = {}
    for policy, episode in episodes:
        episode_edges[(policy, episode)] = flow.add_edge(
            policy_nodes[policy], episode_nodes[(policy, episode)],
            max(0, episode_cap - selected_counts[episode]))
    for group in groups:
        policy, episode, stage = group
        flow.add_edge(episode_nodes[(policy, episode)], group_nodes[group], len(grouped[group]))
        group_edges[group] = flow.add_edge(group_nodes[group], stage_nodes[stage], len(grouped[group]))
    for stage in STAGES:
        flow.add_edge(stage_nodes[stage], sink, stage_targets.get(stage, 0))
    total = flow.max_flow(source_node, sink)
    allocation = {group: edge[3] - edge[1] for group, edge in group_edges.items()}
    # Keep the selected row lookup separate from the graph: rows are materialized
    # after flow so D4 and cross-phase spacing can be checked on actual boards.
    return allocation, grouped, total


def _repair_stage_deficit(selected: list[dict[str, Any]], candidates: list[dict[str, Any]],
                          stage_targets: dict[str, int], stage_actual: Counter,
                          selected_counts: Counter, selected_plies: dict[str, list[int]],
                          used: set[tuple[int, ...]], covered: set[str], blocked: set[tuple[int, ...]],
                          plan: dict[str, Any], split: str) -> int:
    """Perform bounded same-source one-for-one swaps to close phase gaps."""
    spacing = int(plan["targets"]["min_ply_spacing"])
    episode_cap = int(plan["targets"]["per_episode_cap"])
    candidate_by_source_stage: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        if row.get("source_policy") in POLICIES and row.get("stage") in STAGES:
            candidate_by_source_stage[(row["source_policy"], row["stage"])].append(row)
    donor_by_source_stage: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        donor_by_source_stage[(row["source_policy"], row["stage"])].append(row)
    selected_ids = {(row["episode_id"], int(row["ply"]), tuple(row["d4_canonical"])) for row in selected}
    swaps = 0

    def remove_selected(row: dict[str, Any]) -> None:
        identity = (row["episode_id"], int(row["ply"]), tuple(row["d4_canonical"]))
        selected_ids.remove(identity)
        selected.remove(row)
        used.remove(tuple(row["d4_canonical"]))
        selected_counts[row["episode_id"]] -= 1
        selected_plies[row["episode_id"]].remove(int(row["ply"]))
        donor_by_source_stage[(row["source_policy"], row["stage"])].remove(row)
        stage_actual[row["stage"]] -= 1
        if selected_counts[row["episode_id"]] <= 0:
            covered.discard(row["episode_id"])

    def add_selected(row: dict[str, Any]) -> None:
        identity = (row["episode_id"], int(row["ply"]), tuple(row["d4_canonical"]))
        selected_ids.add(identity)
        selected.append(row)
        used.add(tuple(row["d4_canonical"]))
        selected_counts[row["episode_id"]] += 1
        selected_plies[row["episode_id"]].append(int(row["ply"]))
        donor_by_source_stage[(row["source_policy"], row["stage"])].append(row)
        stage_actual[row["stage"]] += 1
        covered.add(row["episode_id"])

    for target_stage in STAGES:
        while stage_actual[target_stage] < stage_targets[target_stage]:
            made_swap = False
            sources = sorted({source for source in POLICIES
                              if stage_actual[target_stage] < stage_targets[target_stage]})
            for source in sources:
                donors = [row for (candidate_source, donor_stage), rows in donor_by_source_stage.items()
                          if candidate_source == source and stage_actual[donor_stage] > stage_targets[donor_stage]
                          for row in rows]
                if not donors:
                    continue
                donors.sort(key=lambda row: (row["episode_id"], row["ply"], tuple(row["d4_canonical"])))
                target_rows = sorted(candidate_by_source_stage[(source, target_stage)],
                                     key=lambda row: (-float(row.get("normalized_teacher_regret", 0.0)),
                                                      -row.get("max_tile", 0), row["ply"],
                                                      tuple(row["d4_canonical"])))
                for candidate in target_rows:
                    candidate_identity = (candidate["episode_id"], int(candidate["ply"]),
                                          tuple(candidate["d4_canonical"]))
                    canonical = tuple(candidate["d4_canonical"])
                    if candidate_identity in selected_ids or canonical in used or canonical in blocked:
                        continue
                    episode_id = candidate["episode_id"]
                    full = selected_counts[episode_id] >= episode_cap
                    conflicts = any(abs(int(candidate["ply"]) - ply) < spacing
                                    for ply in selected_plies[episode_id])
                    same_episode = [row for row in donors if row["episode_id"] == episode_id]
                    donor_options = same_episode if (full or conflicts) else same_episode + [
                        row for row in donors if row["episode_id"] != episode_id]
                    donor = None
                    for possible in donor_options:
                        # A same-episode replacement may remove the conflicting
                        # ply; a cross-episode donor leaves the candidate episode intact.
                        existing = list(selected_plies[episode_id])
                        if possible["episode_id"] == episode_id:
                            existing.remove(int(possible["ply"]))
                        if any(abs(int(candidate["ply"]) - ply) < spacing for ply in existing):
                            continue
                        if possible["episode_id"] != episode_id and full:
                            continue
                        if split == "dev":
                            drops_episode = (possible["episode_id"] != episode_id and
                                             selected_counts[possible["episode_id"]] <= 1)
                            adds_episode = episode_id not in covered
                            if (len(covered) - int(drops_episode) + int(adds_episode) <
                                    int(plan["targets"]["dev_min_episodes"])):
                                continue
                        donor = possible
                        break
                    if donor is None:
                        continue
                    remove_selected(donor)
                    add_selected(candidate)
                    made_swap = True
                    swaps += 1
                    break
                if made_swap:
                    break
            if not made_swap:
                break
    return swaps


def _priority_group_rows(rows: list[dict[str, Any]], want: int,
                        source: str) -> list[dict[str, Any]]:
    """Order a flow group, reserving up to 60% for high-regret Kev errors."""
    rows = list(rows)
    if source not in ("official", "stock") or want <= 1:
        return sorted(rows, key=lambda row: (-row.get("max_tile", 0), -row["ply"],
                                             tuple(row["d4_canonical"])))
    correction_quota = min(len(rows), math.ceil(want * .6))
    regret = sorted(rows, key=lambda row: (-float(row.get("normalized_teacher_regret", 0.0)),
                                           row["ply"], tuple(row["d4_canonical"])))
    correction = regret[:correction_quota]
    chosen = {id(row) for row in correction}
    ordinary = [row for row in sorted(rows, key=lambda row: (row["ply"], tuple(row["d4_canonical"])))
                if id(row) not in chosen]
    remaining = max(0, want - len(correction))
    if remaining and len(ordinary) > remaining:
        indices = [round(index * (len(ordinary) - 1) / (remaining - 1)) if remaining > 1 else len(ordinary) // 2
                   for index in range(remaining)]
        ordinary = [ordinary[index] for index in indices]
    return correction + ordinary


def _select(candidates: list[dict[str, Any]], target: int, split: str,
            plan: dict[str, Any], blocked: set[tuple[int, ...]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ratios = {policy: ratio for policy, ratio in zip(POLICIES,
                                                     plan["targets"].get("source_ratios", (.4, .2, .2, .2)), strict=True)}
    source_targets = _largest_remainder(target, ratios, POLICIES)
    stage_targets = _largest_remainder(target,
                                       dict(zip(STAGES, plan["targets"].get("stage_ratios", (.3, .3, .4)), strict=True)), STAGES)
    by_episode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        if candidate.get("source_policy") not in POLICIES:
            continue
        if tuple(candidate["d4_canonical"]) not in blocked:
            by_episode[candidate["episode_id"]].append(candidate)
    for rows in by_episode.values():
        rows.sort(key=lambda r: (r["ply"], r["episode_id"]))
    selected: list[dict[str, Any]] = []
    used: set[tuple[int, ...]] = set(blocked)
    source_actual, stage_actual = Counter(), Counter()
    covered: set[str] = set()
    selected_counts: Counter[str] = Counter()
    selected_plies: dict[str, list[int]] = defaultdict(list)
    episode_cap = int(plan["targets"]["per_episode_cap"])
    min_spacing = int(plan["targets"]["min_ply_spacing"])
    # Ensure the development split has broad source-episode coverage before
    # filling the count.  A single row per episode is within all source quotas.
    if split == "dev":
        # Coverage is balanced across source policies and picks later phases
        # first, so the first 200 episodes do not become opening-only samples.
        per_source = {source: [] for source in POLICIES}
        for episode_id, rows in by_episode.items():
            per_source[rows[0]["source_policy"]].append(episode_id)
        needed = min(int(plan["targets"]["dev_min_episodes"]), target)
        source_order = list(POLICIES)
        while len(covered) < needed:
            progressed = False
            for source in source_order:
                episodes = [episode for episode in sorted(per_source[source]) if episode not in covered]
                if not episodes:
                    continue
                # A round-robin source pass keeps the promised source coverage.
                episode_id = episodes[0]
                options = [row for row in by_episode[episode_id] if tuple(row["d4_canonical"]) not in used]
                options.sort(key=lambda row: ({"late": 2, "middle": 1, "early": 0}[row["stage"]], row["ply"]), reverse=True)
                row = next((candidate for candidate in options
                            if all(abs(candidate["ply"] - existing["ply"]) >= int(plan["targets"]["min_ply_spacing"])
                                   for existing in selected if existing["episode_id"] == episode_id)), None)
                if row is None:
                    per_source[source] = [candidate for candidate in per_source[source]
                                          if candidate != episode_id]
                    continue
                if source_actual[source] >= source_targets[source]:
                    continue
                selected.append(row)
                used.add(tuple(row["d4_canonical"]))
                covered.add(episode_id)
                selected_counts[episode_id] += 1
                selected_plies[episode_id].append(int(row["ply"]))
                source_actual[row["source_policy"]] += 1
                stage_actual[row["stage"]] += 1
                progressed = True
                if len(covered) >= needed:
                    break
            if not progressed:
                break

    remaining = [row for rows in by_episode.values() for row in rows]
    rejected: set[tuple[str, int, tuple[int, ...]]] = set()
    fallback = False
    while len(selected) < target:
        remaining_target = target - len(selected)
        stage_remaining = ({stage: remaining_target for stage in STAGES} if fallback else
                           {stage: max(0, stage_targets[stage] - stage_actual[stage]) for stage in STAGES})
        allocation, grouped, flow_total = _flow_allocate(
            remaining, remaining_target,
            {source: max(0, source_targets[source] - source_actual[source]) for source in POLICIES},
            stage_remaining, selected_counts, selected_plies, used, plan, rejected)
        if not allocation or not flow_total:
            if not fallback:
                # If phase capacities make an exact phase target impossible,
                # relax only the phase sink and continue honoring source quotas.
                fallback = True
                remaining_stage = {stage: remaining_target for stage in STAGES}
                allocation, grouped, flow_total = _flow_allocate(
                    remaining, remaining_target,
                    {source: max(0, source_targets[source] - source_actual[source]) for source in POLICIES},
                    remaining_stage, selected_counts, selected_plies, used, plan, rejected)
            if not allocation or not flow_total:
                break
        added = 0
        for group in sorted(allocation, key=lambda key: ({"late": 2, "middle": 1, "early": 0}[key[2]], key)):
            want = allocation[group]
            if not want:
                continue
            rows = _priority_group_rows(grouped[group], want, group[0])
            picked = 0
            for row in rows:
                identity = (row["episode_id"], int(row["ply"]), tuple(row["d4_canonical"]))
                if tuple(row["d4_canonical"]) in used or identity in rejected:
                    continue
                episode_id = row["episode_id"]
                if selected_counts[episode_id] >= episode_cap or any(abs(int(row["ply"]) - ply) < min_spacing
                                                                       for ply in selected_plies[episode_id]):
                    rejected.add(identity)
                    continue
                selected.append(row)
                used.add(tuple(row["d4_canonical"]))
                covered.add(episode_id)
                selected_counts[episode_id] += 1
                selected_plies[episode_id].append(int(row["ply"]))
                source_actual[row["source_policy"]] += 1
                stage_actual[row["stage"]] += 1
                picked += 1
                added += 1
                if picked >= want or len(selected) >= target:
                    break
            if picked < want:
                for row in rows:
                    rejected.add((row["episode_id"], int(row["ply"]), tuple(row["d4_canonical"])))
        if not added:
            if not fallback:
                fallback = True
                continue
            break
    repair_swaps = _repair_stage_deficit(selected, candidates, stage_targets, stage_actual,
                                         selected_counts, selected_plies, used, covered, blocked,
                                         plan, split)
    report = dict(target=target, actual=len(selected), source_target=source_targets,
                  source_actual=dict(source_actual), stage_target=stage_targets,
                  stage_actual=dict(stage_actual), episodes=len(covered),
                  deficit=target - len(selected), blocked_historical=len(blocked),
                  stage_repair_swaps=repair_swaps)
    return selected, report


def _stratified_subset(train: list[dict[str, Any]], target: int) -> list[dict[str, Any]]:
    if len(train) <= target:
        return list(train)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train:
        groups[(row["source_policy"], row["stage"])].append(row)
    keys = sorted(groups)
    quotas = _largest_remainder(target, {key: len(groups[key]) / len(train) for key in keys}, keys)
    selected: list[dict[str, Any]] = []
    for key in keys:
        rows = sorted(groups[key], key=lambda r: (r["episode_seed"], r["ply"], r["episode_id"]))
        quota = quotas[key]
        if quota >= len(rows):
            selected.extend(rows)
        elif quota:
            indices = [min(len(rows) - 1, int(((index + .5) * len(rows)) / quota))
                       for index in range(quota)]
            selected.extend(rows[index] for index in indices)
    selected.sort(key=lambda r: (r["episode_seed"], r["ply"], r["episode_id"]))
    return selected[:target]


def _target_status(train_report: dict[str, Any], dev_report: dict[str, Any], plan: dict[str, Any]) -> str:
    full = train_report["actual"] == train_report["target"] and dev_report["actual"] == dev_report["target"]
    coverage = dev_report["episodes"] >= int(plan["targets"]["dev_min_episodes"])
    source_ok = train_report["source_actual"] == train_report["source_target"] and dev_report["source_actual"] == dev_report["source_target"]
    stage_ok = train_report["stage_actual"] == train_report["stage_target"] and dev_report["stage_actual"] == dev_report["stage_target"]
    if not full:
        return "incomplete"
    if not coverage or not source_ok or not stage_ok:
        return "pilot_with_distribution_gaps"
    return "ready"


def build_dataset(run: Path, out: Path, train_count: int = 8000, dev_count: int = 2000,
                  seconds: float = 3600) -> dict[str, Any]:
    """Prepare both splits.  ``out`` must be a new directory."""
    run, out = Path(run).resolve(), Path(out).resolve()
    if out.exists():
        raise DatasetError(f"refusing to overwrite existing output: {out}")
    if train_count < 1 or dev_count < 1 or seconds <= 0:
        raise DatasetError("counts and labeling budget must be positive")
    plan = load_plan(run)
    out.mkdir(parents=True, exist_ok=False)
    (out / "labels").mkdir()
    started = time.monotonic()
    errors: list[str] = []
    episodes: list[dict[str, Any]] = []
    gate_depth: int | None = None
    gate_dll: str | None = None
    try:
        # Even an all-teacher run must be tied to the passing calibration gate;
        # stored trace values are labels, not proof that the gate passed.
        gate_depth = selected_teacher(run, plan)
        gate_dll = _teacher_dll_identity(plan)
    except Exception as error:
        errors.append("teacher gate: " + str(error))
    labeler = _Labeler(run, plan, gate_depth, gate_dll)
    for result_path in _episode_paths(run):
        try:
            episode = _validate_episode(result_path.parent, run)
            if gate_depth is None or gate_dll is None:
                raise DatasetError("teacher gate unavailable")
            _episode_identity(episode, plan, gate_depth, gate_dll)
            episodes.append(episode)
        except DatasetError as error:
            errors.append(str(error))
    historical = _historical_canonicals()
    all_candidates: list[dict[str, Any]] = []
    deadline = time.time() + seconds
    # Labeling and sampling are wrapped in the persistent preparation budget.
    with _plan_budget(run, seconds) as budget:
        deadline = budget.deadline
        for episode in sorted(episodes, key=lambda e: e["episode_id"]):
            if time.time() >= deadline:
                errors.append("labeling budget exhausted")
                break
            candidates, error = _sample_episode(episode, labeler, plan, deadline)
            if error:
                errors.append(f"{episode['episode_id']}: {error}")
            all_candidates.extend(candidates)
    # Development is reserved first, so no D4-equivalent board can leak into train.
    dev_pool = [row for row in all_candidates if row["split"] == "dev"]
    train_pool = [row for row in all_candidates if row["split"] == "train"]
    dev, dev_report = _select(dev_pool, dev_count, "dev", plan, historical)
    dev_keys = {tuple(row["d4_canonical"]) for row in dev}
    train, train_report = _select(train_pool, train_count, "train", plan, historical | dev_keys)
    subset = _stratified_subset(train, int(plan["targets"]["train_subset"]))
    train_seeds, dev_seeds = {row["episode_seed"] for row in train}, {row["episode_seed"] for row in dev}
    final_seeds = set(plan["seeds"]["final_test"])
    if (train_seeds & dev_seeds) or (train_seeds | dev_seeds) & final_seeds:
        errors.append("seed leakage against train/dev/final-test reservation")
    status = _target_status(train_report, dev_report, plan)
    if errors:
        status = "incomplete"
    files = {}
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev), ("train-2000.jsonl", subset)):
        _atomic_jsonl(out / name, rows)
        files[name] = digest(out / name)
    trace_refs = {}
    for row in train + dev:
        trace_refs.setdefault(row["trace_rel"], dict(sha256=row["trace_sha256"],
                                                       seed=row["episode_seed"],
                                                       episode_id=row["episode_id"]))
    manifest = dict(schema_version=SCHEMA_VERSION, created_at=datetime.now(timezone.utc).isoformat(),
        status=status, run=str(run), plan_sha256=digest(run / "plan.json"),
        teacher_manifest_sha256=plan["teacher_manifest_sha256"], files=files,
        train=train_report, dev=dev_report, train_subset=dict(target=int(plan["targets"]["train_subset"]), actual=len(subset)),
        source_policies=list(POLICIES), stages=list(STAGES), historical_canonical_count=len(historical),
        final_test_seed_count=len(final_seeds), final_test_seed_sha256=_json_hash(sorted(final_seeds)),
        trace_refs=trace_refs,
        rules=dict(per_episode_cap=plan["targets"]["per_episode_cap"], min_ply_spacing=plan["targets"]["min_ply_spacing"],
                   tie_range_fraction=plan["targets"]["tie_range_fraction"], d4="canonical board key",
                   dev_reserved_before_train=True, action_values="all legal moves",
                   regret_priority=dict(source_policies=["official", "stock"], max_selected_fraction=.6,
                                        semantics="candidate ordering quota; not a loss, probability, or win rate")),
        episodes_seen=len(episodes), errors=errors[:100], elapsed_seconds=time.monotonic() - started,
        implementation_sha256=digest(Path(__file__)))
    _atomic_json(out / "manifest.json", manifest)
    try:
        verification = verify_dataset(out, run)
    except DatasetError as error:
        # Preserve a reviewable artifact when a source trace is malformed.  A
        # failed verification is never represented as ready.
        verification = dict(passed=False, error=str(error))
        manifest["status"] = "incomplete"
        manifest["errors"] = (manifest.get("errors") or []) + ["verification: " + str(error)]
        _atomic_json(out / "manifest.json", manifest)
    _atomic_json(out / "verification.json", verification)
    final_status = manifest["status"]
    return dict(status=final_status, train=len(train), dev=len(dev), subset=len(subset), errors=len(errors),
                verified=verification["passed"])


def _row_key(row: dict[str, Any]) -> tuple[int, ...]:
    return tuple(flatten(row["board"]))


def verify_dataset(out: Path, run: Path | None = None, recalc_teacher: int = 0) -> dict[str, Any]:
    """Replay every referenced trace and check split, labels, and fingerprints."""
    out = Path(out).resolve()
    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        raise DatasetError("missing manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError("unsupported dataset schema")
    if manifest.get("status") == "ready" and manifest.get("errors"):
        raise DatasetError("ready dataset contains recorded errors")
    run = Path(run or manifest["run"]).resolve()
    if digest(run / "plan.json") != manifest["plan_sha256"]:
        raise DatasetError("preparation plan fingerprint changed")
    plan = load_plan(run)
    try:
        gate_depth = selected_teacher(run, plan)
        gate_dll = _teacher_dll_identity(plan)
    except Exception as error:
        raise DatasetError("teacher gate unavailable: " + str(error)) from error
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for filename, split in (("train.jsonl", "train"), ("dev.jsonl", "dev"), ("train-2000.jsonl", "subset")):
        path = out / filename
        if not path.exists():
            raise DatasetError("missing " + filename)
        if not isinstance(manifest.get("files"), dict) or filename not in manifest["files"]:
            raise DatasetError("manifest is missing the required file hash: " + filename)
        if digest(path) != manifest["files"][filename]:
            raise DatasetError("file fingerprint mismatch: " + filename)
        rows_by_split[split] = read(path)
    trace_cache: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    trace_hashes: dict[str, str] = {}
    canon: dict[str, set[tuple[int, ...]]] = {"train": set(), "dev": set()}
    historical = _historical_canonicals()
    seeds: dict[str, set[int]] = {"train": set(), "dev": set()}
    episode_plys: dict[tuple[str, str], list[int]] = defaultdict(list)
    final_seeds = set(plan["seeds"]["final_test"])
    checked = 0
    for split in ("train", "dev"):
        for row in rows_by_split[split]:
            try:
                board = flatten(row["board"])
                options = legal(board)
            except (KeyError, ValueError) as error:
                raise DatasetError(f"malformed board in {split}") from error
            if (len(options) < 2 or row["valid_moves"] != options or row["split"] != split or
                    row["stage"] != stage_for(board) or row["max_tile"] != max(board) or
                    row["empty_count"] != sum(value == 0 for value in board) or
                    bool(row["crowded"]) != (sum(value == 0 for value in board) <= 4)):
                raise DatasetError(f"invalid legal actions in {split}")
            values = {str(k): float(v) for k, v in row["action_values"].items()}
            if set(values) != set(options) or not all(math.isfinite(v) for v in values.values()):
                raise DatasetError("invalid teacher values")
            best, ties, tolerance = label_values(values, plan["targets"]["tie_range_fraction"])
            if row["action"] != best or row["best_actions"] != ties or abs(float(row["tie_epsilon"]) - tolerance) > 1e-9:
                raise DatasetError("teacher label changed")
            canonical = d4(board)
            if tuple(row["d4_canonical"]) != canonical or canonical in canon[split] or canonical in historical:
                raise DatasetError("D4 duplicate or bad canonical board")
            canon[split].add(canonical)
            seed = int(row["episode_seed"])
            seeds[split].add(seed)
            if seed in final_seeds:
                raise DatasetError("final-test seed entered prepared data")
            episode_plys[(split, row["episode_id"])].append(int(row["ply"]))
            trace_rel = row["trace_rel"]
            if trace_rel not in trace_cache:
                path = run / Path(trace_rel)
                if not path.exists() or digest(path) != row["trace_sha256"]:
                    raise DatasetError("trace fingerprint mismatch")
                trace_hashes[trace_rel] = row["trace_sha256"]
                result, trace_rows = verify_episode(path.parent)
                episode_identity = dict(path=path.parent, result=result)
                _episode_identity(episode_identity, plan, gate_depth, gate_dll)
                trace_cache[trace_rel] = (result, trace_rows)
            result, trace_rows = trace_cache[trace_rel]
            if (row["trace_sha256"] != trace_hashes[trace_rel] or result["seed"] != seed or row["episode_id"] != trace_rel or
                    row["source_policy"] != result.get("source_policy") or
                    row["split"] != result.get("split")):
                raise DatasetError("trace identity mismatch")
            matches = [trace for trace in trace_rows if int(trace["turn"]) - 1 == int(row["ply"])]
            if len(matches) != 1 or matches[0]["before"] != row["board"]:
                raise DatasetError("sample board does not replay from its trace")
            source_action = matches[0].get("action")
            if source_action not in options:
                raise DatasetError("trace action is not legal for the sample board")
            maximum, minimum = max(values.values()), min(values.values())
            expected_regret = maximum - values[source_action]
            expected_normalized = expected_regret / (maximum - minimum) if maximum != minimum else 0.0
            if (row.get("source_action") != source_action or
                    bool(row.get("source_best_hit")) != (source_action in ties) or
                    abs(float(row.get("teacher_regret")) - expected_regret) > 1e-9 or
                    abs(float(row.get("normalized_teacher_regret")) - expected_normalized) > 1e-9):
                raise DatasetError("source-action regret fields changed")
            identity = row.get("teacher_identity") or {}
            if identity.get("values_sha256") != _values_hash(values):
                raise DatasetError("teacher label payload fingerprint mismatch")
            original_values = matches[0].get("action_values")
            if original_values is not None:
                original_values = {str(key): float(value) for key, value in original_values.items()}
                if original_values != values or identity.get("source") != "trace":
                    raise DatasetError("stored label differs from the trace teacher values")
                if (identity.get("depth") != result.get("teacher_depth") or
                        identity.get("teacher_dll_sha256") != result.get("teacher_dll_sha256")):
                    raise DatasetError("trace teacher identity mismatch")
            else:
                if identity.get("source") not in ("teacher", "cache"):
                    raise DatasetError("relabelled sample has no teacher identity")
                if (identity.get("depth") != gate_depth or
                        identity.get("teacher_dll_sha256") != gate_dll):
                    raise DatasetError("relabelled sample teacher identity mismatch")
                cache_key = identity.get("cache_key")
                if not cache_key:
                    raise DatasetError("relabelled sample has no label cache key")
                expected_key = dict(board=list(board), depth=gate_depth,
                                    teacher_dll_sha256=gate_dll)
                if cache_key != _json_hash(expected_key):
                    raise DatasetError("relabelled sample cache key does not bind board/teacher")
                cache_path = run / "labels" / (str(cache_key) + ".json")
                if not cache_path.exists():
                    raise DatasetError("label cache entry is missing")
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                if (cache.get("key") != expected_key or cache.get("key_sha256") != cache_key or
                        cache.get("payload_sha256") != _values_hash(values) or
                        {str(key): float(value) for key, value in cache.get("action_values", {}).items()} != values):
                    raise DatasetError("label cache payload fingerprint mismatch")
            checked += 1
    if seeds["train"] & seeds["dev"]:
        raise DatasetError("train/dev seed leakage")
    if canon["train"] & canon["dev"]:
        raise DatasetError("train/dev D4 leakage")
    cap = int(plan["targets"]["per_episode_cap"])
    spacing = int(plan["targets"]["min_ply_spacing"])
    for key, plys in episode_plys.items():
        if len(plys) > cap or any(b - a < spacing for a, b in zip(sorted(plys), sorted(plys)[1:])):
            raise DatasetError("per-episode cap or spacing violated")
    train_by_key = {(r["episode_id"], int(r["ply"])): r for r in rows_by_split["train"]}
    subset_keys = [(r["episode_id"], int(r["ply"])) for r in rows_by_split["subset"]]
    if (len(set(subset_keys)) != len(subset_keys) or
            any(key not in train_by_key or train_by_key[key] != row
                for key, row in zip(subset_keys, rows_by_split["subset"], strict=True)) or
            len(rows_by_split["subset"]) > int(plan["targets"]["train_subset"])):
        raise DatasetError("train subset is not a subset")
    def actual_report(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
        source_counts = Counter(row["source_policy"] for row in rows)
        stage_counts = Counter(row["stage"] for row in rows)
        target = int(manifest[split]["target"])
        source_target = _largest_remainder(target,
                                           dict(zip(POLICIES, plan["targets"].get("source_ratios", (.4, .2, .2, .2)), strict=True)), POLICIES)
        stage_target = _largest_remainder(target,
                                          dict(zip(STAGES, plan["targets"].get("stage_ratios", (.3, .3, .4)), strict=True)), STAGES)
        return dict(target=target, actual=len(rows),
                    source_target=source_target,
                    source_actual={source: source_counts[source] for source in POLICIES},
                    stage_target=stage_target,
                    stage_actual={stage: stage_counts[stage] for stage in STAGES},
                    episodes=len({row["episode_id"] for row in rows}))
    for split in ("train", "dev"):
        section = manifest.get(split)
        if not isinstance(section, dict) or any(field not in section for field in
                                                ("target", "actual", "source_target", "source_actual",
                                                 "stage_target", "stage_actual", "episodes")):
            raise DatasetError("manifest is missing the required " + split + " distribution fields")
        actual = actual_report(rows_by_split[split], split)
        for field in ("target", "actual", "source_target", "source_actual", "stage_target", "stage_actual", "episodes"):
            if actual[field] != section[field]:
                raise DatasetError(f"manifest {split}.{field} disagrees with the exported rows")
    subset_section = manifest.get("train_subset")
    expected_subset = min(int(plan["targets"]["train_subset"]), len(rows_by_split["train"]))
    if (not isinstance(subset_section, dict) or subset_section.get("actual") != len(rows_by_split["subset"]) or
            len(rows_by_split["subset"]) != expected_subset or
            subset_section.get("target") != int(plan["targets"]["train_subset"])):
        raise DatasetError("manifest train subset counts disagree with the exported rows")
    expected_status = _target_status(actual_report(rows_by_split["train"], "train"),
                                     actual_report(rows_by_split["dev"], "dev"), plan)
    if manifest.get("errors"):
        expected_status = "incomplete"
    if manifest.get("status") != expected_status:
        raise DatasetError("manifest status is inconsistent with counts or errors")
    if recalc_teacher:
        # This optional hook is intentionally bounded; the normal verification
        # remains model-free and checks the stored, all-action labels.
        from .teacher import Teacher
        depth = selected_teacher(run, plan)
        teacher = Teacher(plan["teacher_dir"], depth)
        for row in rows_by_split["train"][:recalc_teacher]:
            got = teacher.values(flatten(row["board"]))
            for action in row["valid_moves"]:
                if abs(float(got[action]) - float(row["action_values"][action])) > 1e-5:
                    raise DatasetError("teacher recheck mismatch")
    return dict(passed=True, checked_rows=checked, train=len(rows_by_split["train"]),
                dev=len(rows_by_split["dev"]), subset=len(rows_by_split["subset"]),
                traces=len(trace_cache), episodes={split: len({r["episode_id"] for r in rows_by_split[split]})
                                                  for split in ("train", "dev")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"), nargs="?", default="build")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=8000)
    parser.add_argument("--dev-count", type=int, default=2000)
    parser.add_argument("--seconds", type=float, default=3600)
    parser.add_argument("--recalc-teacher", type=int, default=0)
    args = parser.parse_args()
    if args.command == "build":
        result = build_dataset(args.run, args.out, args.train_count, args.dev_count,
                               args.seconds)
    else:
        result = verify_dataset(args.out, args.run, args.recalc_teacher)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

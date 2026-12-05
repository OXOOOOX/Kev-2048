"""Dataset collection, teacher labeling, deduplication, isolation, and manifest generation."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .. import native
from ..data import digest, read, write
from ..game import Game, d4, flatten, legal, nested
from ..preparation import identity
from ..prepared_data import stage_for
from ..teacher import Teacher, labels as teacher_labels
from .metrics import CUTOFFS, SEVERE_NORMALIZED_MIN, empty_bucket


TEACHER_DIR = Path(".cache/teacher-build-v2")
ORIG_4K_PATH = Path("runs/round14-keep-teacher-128-20261124/data/train.jsonl")
ORIG_4K_SHA256 = "311bbe349d63acd6121db8aa939051343b70343df512e96d3c485ad015e7cdc2"
HIST_256_PATH = Path("runs/round15-selection-learnability-20261124/data/panel.jsonl")
HIST_256_SHA256 = "ec688a74aa2a89fd43ba99bb439dea40e2b1b64aedbe381ed5a7227bd69919bc"
R18_POP_PATH = Path("runs/round18-hard-fit-4k-20261124/population/rows.jsonl")
PREP_PLAN_PATH = Path("runs/preparation-20261123/plan.json")
FINAL_TEST_IDENTITY = "e42cf2e5a4d946c0b057304b97a8d2405a494cbcce1d8d4ef652001c889b932d"

# Fresh disjoint seed namespaces (all historical seeds <= 2911239229)
SEED_RANGES = {
    "dev_teacher": (3011240000, 3011240999),
    "dev_s0": (3011241000, 3011241999),
    "gameplay_screen_10": (3011242000, 3011242009),
    "gameplay_confirm_30": (3011242010, 3011242039),
    "train_teacher": (3011243000, 3011245999),
    "train_s0": (3011246000, 3011249999),
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def board_sha256(board: list[list[int]]) -> str:
    flat = flatten(board)
    return hashlib.sha256(",".join(str(v) for v in flat).encode("ascii")).hexdigest()


def d4_sha256(board: list[list[int]]) -> str:
    canon = d4(flatten(board))
    return hashlib.sha256(",".join(str(v) for v in canon).encode("ascii")).hexdigest()


def _atomic_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _teacher_episode_worker(args: tuple[str, int, int, int]) -> dict[str, Any]:
    """Run one complete depth-3 teacher game on CPU; return raw episode boards + teacher values."""
    teacher_dir_str, seed, depth, cap = args
    t0 = time.perf_counter()
    t = Teacher(Path(teacher_dir_str), depth=depth)
    dll_sha = t.manifest["dll_sha256"]
    g = Game.seeded(seed)
    records = []
    label_failures = 0
    while g.turn < cap and max(g.state) < 2048 and (opts := legal(g.state)):
        before = g.state
        try:
            vals = t.values(before)
            best, best_set, eps = teacher_labels(vals) if len(opts) >= 2 else (opts[0], [opts[0]], 0.0)
        except Exception:
            label_failures += 1
            break
        if len(opts) >= 2:
            stage = stage_for(before)
            if stage in ("early", "middle", "late"):
                records.append({
                    "board": nested(before),
                    "valid_moves": opts,
                    "action_values": vals,
                    "action": best,
                    "best_actions": best_set,
                    "tie_epsilon": eps,
                    "source_action": best,
                    "source_best_hit": True,
                    "teacher_regret": 0.0,
                    "normalized_teacher_regret": 0.0,
                    "ply": g.turn,
                    "stage": stage,
                    "max_tile": max(before),
                    "empty_count": before.count(0),
                    "d4_canonical": list(d4(before)),
                })
        g.step(best)
    elapsed = time.perf_counter() - t0
    stop = "target_2048" if max(g.state) >= 2048 else ("terminal" if not legal(g.state) else "cap")
    return {
        "seed": seed,
        "source_policy": "teacher",
        "turns": g.turn,
        "score": g.score,
        "max_tile": max(g.state),
        "stop": stop,
        "elapsed_seconds": elapsed,
        "label_failures": label_failures,
        "teacher_dll_sha256": dll_sha,
        "records": records,
    }


def _label_boards_worker(args: tuple[str, int, list[tuple[int, ...]]]) -> tuple[list[dict[str, Any] | None], float, int]:
    """Label a batch of boards with depth-3 teacher on CPU."""
    teacher_dir_str, depth, boards = args
    t0 = time.perf_counter()
    t = Teacher(Path(teacher_dir_str), depth=depth)
    dll_sha = t.manifest["dll_sha256"]
    out: list[dict[str, Any] | None] = []
    failures = 0
    for b in boards:
        opts = legal(b)
        if len(opts) < 2:
            out.append(None)
            continue
        try:
            vals = t.values(b)
            best, best_set, eps = teacher_labels(vals)
            out.append({
                "action_values": vals,
                "action": best,
                "best_actions": best_set,
                "tie_epsilon": eps,
                "teacher_dll_sha256": dll_sha,
            })
        except Exception:
            failures += 1
            out.append(None)
    return out, time.perf_counter() - t0, failures


def collect_teacher_episodes(
    seeds: list[int],
    *,
    teacher_dir: Path = TEACHER_DIR,
    depth: int = 3,
    cap: int = 5000,
    workers: int = 6,
    collection_log: Path | None = None,
    run_id: str = "",
    split_tag: str = "train",
    raw_cache_dir: Path | None = None,
    watch=None,
    watch_offset: int = 0,
    watch_total: int = 0,
) -> list[dict[str, Any]]:
    if raw_cache_dir is not None:
        raw_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_by_seed: dict[int, dict[str, Any]] = {}
    missing_seeds: list[int] = []
    for s in seeds:
        if raw_cache_dir is not None:
            cp = raw_cache_dir / f"{split_tag}_teacher_{s}.json"
            if cp.is_file():
                cached_by_seed[s] = json.loads(cp.read_text(encoding="utf-8"))
                continue
        missing_seeds.append(s)

    if missing_seeds:
        tasks = [(str(teacher_dir.resolve()), s, depth, cap) for s in missing_seeds]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for ep in ex.map(_teacher_episode_worker, tasks):
                cached_by_seed[ep["seed"]] = ep
                if raw_cache_dir is not None:
                    write(raw_cache_dir / f"{split_tag}_teacher_{ep['seed']}.json", ep)
                if watch is not None and (len(cached_by_seed) % 8 == 0 or len(cached_by_seed) == len(seeds)):
                    done_all = watch_offset + len(cached_by_seed)
                    tot_all = watch_total or len(seeds)
                    watch.emit_data_collection(
                        step=done_all, total=tot_all, stage=f"{split_tag}_teacher",
                        complete_games=done_all, requested_games=tot_all,
                    )
                if collection_log is not None:
                    _append_jsonl(collection_log, {
                        "schema_version": 1,
                        "run_id": run_id,
                        "timestamp": now_iso(),
                        "event": "teacher_episode",
                        "split_tag": split_tag,
                        "source_policy": "teacher",
                        "seed": ep["seed"],
                        "turns": ep["turns"],
                        "score": ep["score"],
                        "max_tile": ep["max_tile"],
                        "stop": ep["stop"],
                        "candidate_rows": len(ep["records"]),
                        "label_failures": ep["label_failures"],
                        "elapsed_seconds": ep["elapsed_seconds"],
                    })
    return [cached_by_seed[s] for s in seeds]


def collect_s0_episodes(
    seeds: list[int],
    *,
    base_dir: Path,
    s0_dir: Path,
    teacher_dir: Path = TEACHER_DIR,
    depth: int = 3,
    cap: int = 5000,
    batch_games: int = 32,
    label_workers: int = 6,
    collection_log: Path | None = None,
    run_id: str = "",
    split_tag: str = "train",
    raw_cache_dir: Path | None = None,
    watch=None,
    watch_offset: int = 0,
    watch_total: int = 0,
) -> list[dict[str, Any]]:
    """Collect S0 trajectories on GPU (merged FP32, dynamic full-batch refill queue) and label on CPU."""
    from .. import improve_lora, round21_lora_fit as fit

    if raw_cache_dir is not None:
        raw_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_by_seed: dict[int, dict[str, Any]] = {}
    missing_seeds: list[int] = []
    for s in seeds:
        if raw_cache_dir is not None:
            cp = raw_cache_dir / f"{split_tag}_s0_{s}.json"
            if cp.is_file():
                cached_by_seed[s] = json.loads(cp.read_text(encoding="utf-8"))
                continue
        missing_seeds.append(s)

    if not missing_seeds:
        return [cached_by_seed[s] for s in seeds]

    s0_head_sha = digest(s0_dir / "head.pt")
    tok, model, _ = native.local_model(base_dir.resolve(), s0_dir.resolve(), "cuda")
    fit.no_dropout(model)
    model.eval().requires_grad_(False)

    lru: OrderedDict[tuple[int, ...], str] = OrderedDict()
    cache_hits = 0
    cache_misses = 0

    def _label_and_persist(raw_eps: list[dict[str, Any]]) -> None:
        if not raw_eps:
            return
        unique_states = list({m["state"] for ep in raw_eps for m in ep["moves"]})
        if watch is not None:
            watch.emit_teacher_labeling(step=0, total=max(1, len(unique_states)), stage=f"{split_tag}_s0_label")
        chunk_sz = max(1, (len(unique_states) + label_workers * 4 - 1) // (label_workers * 4))
        chunks = [unique_states[i : i + chunk_sz] for i in range(0, len(unique_states), chunk_sz)]
        state_labels: dict[tuple[int, ...], dict[str, Any] | None] = {}
        t_lbl = time.perf_counter()
        with ProcessPoolExecutor(max_workers=label_workers) as ex:
            results = list(ex.map(_label_boards_worker, [(str(teacher_dir.resolve()), depth, c) for c in chunks]))
        for c, (lbls, _dt, _fails) in zip(chunks, results, strict=True):
            for st, lbl in zip(c, lbls, strict=True):
                state_labels[st] = lbl
        lbl_seconds = time.perf_counter() - t_lbl
        if watch is not None:
            watch.emit_teacher_labeling(step=len(unique_states), total=max(1, len(unique_states)), stage=f"{split_tag}_s0_label")

        for ep in raw_eps:
            recs = []
            ep_fails = 0
            for m in ep["moves"]:
                lbl = state_labels.get(m["state"])
                if lbl is None:
                    ep_fails += 1
                    continue
                vals = lbl["action_values"]
                high, low = max(vals.values()), min(vals.values())
                span = high - low
                src = m["source_action"]
                hit = src in lbl["best_actions"]
                raw_gap = float(high - vals[src])
                norm_reg = 0.0 if (hit or span <= 0.0) else float(raw_gap / span)
                recs.append({
                    "board": m["board"],
                    "valid_moves": m["valid_moves"],
                    "action_values": vals,
                    "action": lbl["action"],
                    "best_actions": lbl["best_actions"],
                    "tie_epsilon": lbl["tie_epsilon"],
                    "source_action": src,
                    "source_best_hit": hit,
                    "teacher_regret": raw_gap,
                    "normalized_teacher_regret": norm_reg,
                    "ply": m["ply"],
                    "stage": m["stage"],
                    "max_tile": m["max_tile"],
                    "empty_count": m["empty_count"],
                    "d4_canonical": m["d4_canonical"],
                    "teacher_dll_sha256": lbl["teacher_dll_sha256"],
                })
            ep_out = {
                "seed": ep["seed"],
                "source_policy": "s0",
                "source_weight_sha256": s0_head_sha,
                "turns": ep["turns"],
                "score": ep["score"],
                "max_tile": ep["max_tile"],
                "stop": ep["stop"],
                "elapsed_seconds": ep["rollout_seconds_share"],
                "label_seconds_share": lbl_seconds / max(1, len(raw_eps)),
                "label_failures": ep_fails,
                "records": recs,
            }
            cached_by_seed[ep_out["seed"]] = ep_out
            if raw_cache_dir is not None:
                write(raw_cache_dir / f"{split_tag}_s0_{ep_out['seed']}.json", ep_out)
            if collection_log is not None:
                _append_jsonl(collection_log, {
                    "schema_version": 1,
                    "run_id": run_id,
                    "timestamp": now_iso(),
                    "event": "s0_episode",
                    "split_tag": split_tag,
                    "source_policy": "s0",
                    "source_weight_sha256": s0_head_sha,
                    "seed": ep_out["seed"],
                    "turns": ep_out["turns"],
                    "score": ep_out["score"],
                    "max_tile": ep_out["max_tile"],
                    "stop": ep_out["stop"],
                    "candidate_rows": len(recs),
                    "label_failures": ep_fails,
                    "rollout_seconds_share": ep_out["elapsed_seconds"],
                    "label_seconds_share": ep_out["label_seconds_share"],
                    "lru_hits_total": cache_hits,
                    "lru_misses_total": cache_misses,
                })

    try:
        # Dynamic refill queue keeps batch_games active simultaneously on GPU!
        pending_iter = iter(missing_seeds)
        active: list[dict[str, Any]] = []
        finished_buf: list[dict[str, Any]] = []

        def _refill():
            while len(active) < batch_games:
                try:
                    s = next(pending_iter)
                except StopIteration:
                    break
                active.append({"seed": s, "game": Game.seeded(s), "moves": [], "started": time.perf_counter()})

        _refill()
        t_chunk0 = time.perf_counter()
        with torch.inference_mode():
            while active:
                to_infer_idx = []
                to_infer_rows = []
                chosen: dict[int, str] = {}
                for idx, slot in enumerate(active):
                    g = slot["game"]
                    opts = legal(g.state)
                    if g.state in lru:
                        lru.move_to_end(g.state)
                        chosen[idx] = lru[g.state]
                        cache_hits += 1
                    else:
                        to_infer_idx.append(idx)
                        to_infer_rows.append({"board": nested(g.state), "valid_moves": opts})
                        cache_misses += 1

                if to_infer_rows:
                    encs = [native.record(tok, model, r) for r in to_infer_rows]
                    logits = fit.live_logits(model, encs)
                    for idx, r, z in zip(to_infer_idx, to_infer_rows, logits, strict=True):
                        probs = z.float().softmax(-1).cpu().tolist()
                        act = r["valid_moves"][max(range(len(probs)), key=probs.__getitem__)]
                        chosen[idx] = act
                        lru[active[idx]["game"].state] = act
                        if len(lru) > 200_000:
                            lru.popitem(last=False)

                still_active = []
                for idx, slot in enumerate(active):
                    g = slot["game"]
                    before = g.state
                    opts = legal(before)
                    act = chosen[idx]
                    if len(opts) >= 2:
                        st = stage_for(before)
                        if st in ("early", "middle", "late"):
                            slot["moves"].append({
                                "state": before,
                                "board": nested(before),
                                "valid_moves": opts,
                                "source_action": act,
                                "ply": g.turn,
                                "stage": st,
                                "max_tile": max(before),
                                "empty_count": before.count(0),
                                "d4_canonical": list(d4(before)),
                            })
                    g.step(act)
                    if g.turn < cap and max(g.state) < 2048 and legal(g.state):
                        still_active.append(slot)
                    else:
                        stop = "target_2048" if max(g.state) >= 2048 else ("terminal" if not legal(g.state) else "cap")
                        finished_buf.append({
                            "seed": slot["seed"],
                            "source_policy": "s0",
                            "source_weight_sha256": s0_head_sha,
                            "turns": g.turn,
                            "score": g.score,
                            "max_tile": max(g.state),
                            "stop": stop,
                            "rollout_seconds_share": time.perf_counter() - slot["started"],
                            "moves": slot["moves"],
                        })
                active = still_active
                _refill()

                if len(finished_buf) >= 32:
                    _label_and_persist(finished_buf)
                    if watch is not None:
                        done_all = watch_offset + len(cached_by_seed)
                        tot_all = watch_total or len(seeds)
                        watch.emit_data_collection(
                            step=done_all, total=tot_all, stage=f"{split_tag}_s0",
                            complete_games=done_all, requested_games=tot_all,
                        )
                    print(
                        f"[data:{split_tag}] Persisted {len(cached_by_seed)}/{len(seeds)} S0 episodes "
                        f"(chunk {time.perf_counter() - t_chunk0:.1f}s)",
                        flush=True,
                    )
                    finished_buf = []
                    t_chunk0 = time.perf_counter()

        if finished_buf:
            _label_and_persist(finished_buf)
            print(f"[data:{split_tag}] Persisted {len(cached_by_seed)}/{len(seeds)} S0 episodes", flush=True)
    finally:
        del model, tok
        improve_lora._free_cuda()

    return [cached_by_seed[s] for s in seeds]


def is_high_cost(rec: dict[str, Any]) -> bool:
    stage = rec["stage"]
    cutoff = CUTOFFS.get(stage)
    if cutoff is None:
        return False
    return bool(
        (not rec["source_best_hit"])
        and (rec["normalized_teacher_regret"] >= SEVERE_NORMALIZED_MIN)
        and (rec["teacher_regret"] >= cutoff)
    )


def enrich_row(
    raw: dict[str, Any],
    *,
    row_id: str,
    split: str,
    sampling_category: str,
    source_policy: str | None = None,
    source_weight_sha256: str | None = None,
    episode_seed: int | None = None,
    episode_id: str | None = None,
    teacher_dll_sha256: str | None = None,
) -> dict[str, Any]:
    board = raw["board"]
    flat = flatten(board)
    canon = list(d4(flat))
    b_sha = board_sha256(board)
    d4_sha = d4_sha256(board)
    pol = source_policy or raw.get("source_policy", "unknown")
    seed = int(episode_seed if episode_seed is not None else raw["episode_seed"])
    ep_id = episode_id or raw.get("episode_id") or f"{pol}/{seed}"
    t_id = raw.get("teacher_identity")
    if not isinstance(t_id, dict):
        t_id = {
            "source": "nneonneo/2048-ai",
            "revision": "41e298f4571a9505e421e3a19af7a1cb372a368c",
            "depth": 3,
            "chance_cutoff": 1e-4,
            "tie_range_fraction": 0.01,
            "teacher_dll_sha256": teacher_dll_sha256 or raw.get("teacher_dll_sha256"),
        }
    return {
        "row_id": row_id,
        "board": board,
        "board_sha256": b_sha,
        "d4_canonical": canon,
        "d4_sha256": d4_sha,
        "valid_moves": list(raw["valid_moves"]),
        "action_values": dict(raw["action_values"]),
        "action": raw["action"],
        "best_actions": list(raw["best_actions"]),
        "tie_epsilon": float(raw["tie_epsilon"]),
        "teacher_identity": t_id,
        "source_policy": pol,
        "source_weight_sha256": source_weight_sha256 or raw.get("source_weight_sha256"),
        "source_action": raw.get("source_action", raw["action"]),
        "source_best_hit": bool(raw.get("source_best_hit", raw.get("source_action", raw["action"]) in raw["best_actions"])),
        "teacher_regret": float(raw.get("teacher_regret", 0.0)),
        "normalized_teacher_regret": float(raw.get("normalized_teacher_regret", 0.0)),
        "episode_seed": seed,
        "episode_id": ep_id,
        "ply": int(raw["ply"]),
        "stage": raw["stage"],
        "max_tile": int(raw.get("max_tile", max(flat))),
        "empty_count": int(raw.get("empty_count", flat.count(0))),
        "empty_bucket": empty_bucket(int(raw.get("empty_count", flat.count(0)))),
        "sampling_category": sampling_category,
        "split": split,
        "trace_identity": raw.get("trace_sha256") or raw.get("trace_rel") or raw.get("trace_path") or f"seeded:{ep_id}",
    }


def _select_from_episodes(
    episodes: list[dict[str, Any]],
    quotas: dict[str, int],
    *,
    seen_d4: set[str],
    ep_counts: Counter,
    ep_ord_plies: dict[str, list[int]],
    max_per_episode: int,
    min_ply_spacing: int,
    high_cost_only: bool,
    sampling_category: str,
    split: str,
    row_id_prefix: str,
    start_row_index: int,
    salt: str,
    include_high_cost: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int], int]:
    """Deterministically select boards meeting stage quotas, respecting D4 uniqueness, episode cap & spacing."""
    # Gather all eligible candidates per stage
    by_stage: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for ep in episodes:
        ep_id = f"{ep['source_policy']}/{ep['seed']}"
        for rec in ep["records"]:
            st = rec["stage"]
            if quotas.get(st, 0) <= 0:
                continue
            hc = is_high_cost(rec)
            if high_cost_only and not hc:
                continue
            if (not high_cost_only) and (not include_high_cost) and hc:
                continue
            d4_h = d4_sha256(rec["board"])
            if d4_h in seen_d4:
                continue
            # Deterministic hash key independent of model accuracy
            sort_key = identity([salt, ep_id, rec["ply"], d4_h])
            by_stage[st].append((sort_key, ep, rec))

    selected: list[dict[str, Any]] = []
    shortfalls: dict[str, int] = {}
    dup_excluded = 0
    row_idx = start_row_index

    for st in ("early", "middle", "late"):
        target = quotas.get(st, 0)
        if target <= 0:
            continue
        cands = sorted(by_stage[st], key=lambda x: x[0])
        picked = 0
        for _, ep, rec in cands:
            if picked >= target:
                break
            ep_id = f"{ep['source_policy']}/{ep['seed']}"
            d4_h = d4_sha256(rec["board"])
            if d4_h in seen_d4:
                dup_excluded += 1
                continue
            if ep_counts[ep_id] >= max_per_episode:
                continue
            if not high_cost_only:
                if any(abs(rec["ply"] - p) < min_ply_spacing for p in ep_ord_plies[ep_id]):
                    continue
            seen_d4.add(d4_h)
            ep_counts[ep_id] += 1
            if not high_cost_only:
                ep_ord_plies[ep_id].append(rec["ply"])
            selected.append(
                enrich_row(
                    rec,
                    row_id=f"{row_id_prefix}:{row_idx:06d}",
                    split=split,
                    sampling_category=sampling_category,
                    source_policy=ep["source_policy"],
                    source_weight_sha256=ep.get("source_weight_sha256"),
                    episode_seed=ep["seed"],
                    episode_id=ep_id,
                    teacher_dll_sha256=ep.get("teacher_dll_sha256") or rec.get("teacher_dll_sha256"),
                )
            )
            row_idx += 1
            picked += 1
        if picked < target:
            shortfalls[st] = target - picked

    return selected, shortfalls, dup_excluded


def summarize_dataset(rows: list[dict[str, Any]], orig_count: int = 0) -> dict[str, Any]:
    exact_boards = {r["board_sha256"] for r in rows}
    d4_classes = {r["d4_sha256"] for r in rows}
    seeds = {r["episode_seed"] for r in rows}
    ep_counts = Counter(r["episode_id"] for r in rows)
    vals = sorted(ep_counts.values())
    p95 = float(np.percentile(vals, 95)) if vals else 0.0
    return {
        "raw_records": len(rows),
        "unique_exact_boards": len(exact_boards),
        "unique_d4_classes": len(d4_classes),
        "unique_source_seeds": len(seeds),
        "unique_source_episodes": len(ep_counts),
        "rows_per_episode": {
            "mean": float(len(rows) / len(ep_counts)) if ep_counts else 0.0,
            "max": max(vals) if vals else 0,
            "p95": p95,
        },
        "retained_orig_4k": orig_count,
        "new_rows": len(rows) - orig_count,
        "stage_counts": dict(Counter(r["stage"] for r in rows)),
        "max_tile_counts": {str(k): v for k, v in sorted(Counter(r["max_tile"] for r in rows).items())},
        "empty_bucket_counts": dict(Counter(r["empty_bucket"] for r in rows)),
        "source_policy_counts": dict(Counter(r["source_policy"] for r in rows)),
        "sampling_category_counts": dict(Counter(r["sampling_category"] for r in rows)),
    }


def _collect_historical_seeds() -> tuple[set[int], set[int]]:
    plan = json.loads(PREP_PLAN_PATH.read_text(encoding="utf-8"))
    final_test = plan["seeds"]["final_test"]
    if identity(final_test) != FINAL_TEST_IDENTITY or len(final_test) != 500:
        raise ValueError("Final test seed list identity mismatch")
    final_set = set(final_test)
    all_hist = {s for pool in plan["seeds"].values() for s in pool}
    for p in (ORIG_4K_PATH, HIST_256_PATH):
        for r in read(p):
            all_hist.add(int(r["episode_seed"]))
    return all_hist, final_set


def build_all_datasets(
    run_root: Path,
    run_id: str,
    *,
    base_dir: Path,
    s0_dir: Path,
    teacher_dir: Path = TEACHER_DIR,
    workers: int = 6,
    watch=None,
) -> dict[str, Any]:
    """Build and freeze dev-full-512, dev-fast-128, dev-historical-256, train-probe-128, train-4k/8k/20k."""
    data_dir = run_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify fixed input SHA-256s
    if digest(ORIG_4K_PATH) != ORIG_4K_SHA256:
        raise ValueError("orig 4k SHA-256 mismatch")
    if digest(HIST_256_PATH) != HIST_256_SHA256:
        raise ValueError("historical 256 dev panel SHA-256 mismatch")

    hist_seeds, final_test_seeds = _collect_historical_seeds()
    for name, (lo, hi) in SEED_RANGES.items():
        if set(range(lo, hi + 1)) & hist_seeds:
            raise ValueError(f"Seed namespace {name} overlaps historical/final_test seeds!")

    collection_log = data_dir / "collection.jsonl"
    raw_cache_dir = Path(".cache/head-capacity-raw-episodes") / run_id
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Load & enrich orig-4k, historical-256, and train-probe-128
    orig_raw = read(ORIG_4K_PATH)
    if len(orig_raw) != 4000:
        raise ValueError(f"Expected 4000 orig rows, got {len(orig_raw)}")
    train_4k = [
        enrich_row(
            r,
            row_id=f"train-4000:{i:06d}",
            split="train-4000",
            sampling_category=f"legacy_orig_4k_{r.get('source_policy', 'unknown')}",
        )
        for i, r in enumerate(orig_raw)
    ]

    hist_raw = read(HIST_256_PATH)
    dev_hist_256 = [
        enrich_row(
            r,
            row_id=f"dev-historical-256:{i:06d}",
            split="dev-historical-256",
            sampling_category="historical_hard_panel",
        )
        for i, r in enumerate(hist_raw)
    ]

    # Build train-probe-128: 64 hard from R18's 103 audited stable hard rows + 64 ordinary from orig-4k
    r18_pop = read(R18_POP_PATH)
    hard_indices = [
        int(r["index"]) for r in r18_pop if r["group"] == "hard" and r["teacher_audit"]["stable_best_set"]
    ]
    if len(hard_indices) != 103:
        raise ValueError(f"Expected 103 audited hard rows in R18, got {len(hard_indices)}")
    hard_sorted = sorted(hard_indices, key=lambda idx: identity(["hc-train-probe-hard-v1", train_4k[idx]["board_sha256"]]))
    probe_hard_idx = hard_sorted[:64]
    hard_set = set(hard_indices)
    ord_candidates = [i for i in range(4000) if i not in hard_set]
    ord_sorted = sorted(ord_candidates, key=lambda idx: identity(["hc-train-probe-ord-v1", train_4k[idx]["board_sha256"]]))
    probe_ord_idx = ord_sorted[:64]
    train_probe_128 = []
    for idx in probe_hard_idx:
        row = dict(train_4k[idx])
        row["probe_group"] = "hard_audited_64"
        row["orig_train_index"] = idx
        train_probe_128.append(row)
    for idx in probe_ord_idx:
        row = dict(train_4k[idx])
        row["probe_group"] = "ordinary_64"
        row["orig_train_index"] = idx
        train_probe_128.append(row)

    # Track D4 hashes already used in orig-4k and hist-256
    orig_d4 = {r["d4_sha256"] for r in train_4k}
    hist_d4 = {r["d4_sha256"] for r in dev_hist_256}
    seen_all_d4 = set(orig_d4) | set(hist_d4)

    # 2. Collect independent episodes for dev-full-512 (early 224, middle 192, late 96; >= 64 episodes, max 8/ep)
    print("[data] Collecting dev-512 episodes (teacher + S0)...", flush=True)
    dev_t_seeds = list(range(SEED_RANGES["dev_teacher"][0], SEED_RANGES["dev_teacher"][0] + 64))
    dev_s0_seeds = list(range(SEED_RANGES["dev_s0"][0], SEED_RANGES["dev_s0"][0] + 64))
    t0_dev = time.perf_counter()
    dev_t_eps = collect_teacher_episodes(
        dev_t_seeds, teacher_dir=teacher_dir, workers=workers, collection_log=collection_log, run_id=run_id, split_tag="dev",
        raw_cache_dir=raw_cache_dir, watch=watch, watch_offset=0, watch_total=608,
    )
    dev_s0_eps = collect_s0_episodes(
        dev_s0_seeds, base_dir=base_dir, s0_dir=s0_dir, teacher_dir=teacher_dir,
        batch_games=32, label_workers=workers, collection_log=collection_log, run_id=run_id, split_tag="dev",
        raw_cache_dir=raw_cache_dir, watch=watch, watch_offset=64, watch_total=608,
    )
    dev_collect_seconds = time.perf_counter() - t0_dev

    dev_ep_counts: Counter = Counter()
    dev_ep_plies: dict[str, list[int]] = defaultdict(list)
    dev_rows: list[dict[str, Any]] = []

    # Representative S0 boards (including both ordinary and high-cost S0 mistakes) + independent teacher boards
    s0_dev_sel, s0_dev_short, _ = _select_from_episodes(
        dev_s0_eps, {"early": 112, "middle": 96, "late": 32},
        seen_d4=seen_all_d4, ep_counts=dev_ep_counts, ep_ord_plies=dev_ep_plies,
        max_per_episode=8, min_ply_spacing=4, high_cost_only=False, include_high_cost=True,
        sampling_category="dev_s0_representative", split="dev-full-512",
        row_id_prefix="dev-full-512", start_row_index=0, salt="hc-dev512-s0-v1",
    )
    dev_rows.extend(s0_dev_sel)
    # Include some S0 high-cost if S0 ordinary didn't fill S0 target, then teacher fills exact remaining to 224/192/96
    cur_stage = Counter(r["stage"] for r in dev_rows)
    rem_dev = {
        "early": 224 - cur_stage["early"],
        "middle": 192 - cur_stage["middle"],
        "late": 96 - cur_stage["late"],
    }
    t_dev_sel, t_dev_short, _ = _select_from_episodes(
        dev_t_eps, rem_dev,
        seen_d4=seen_all_d4, ep_counts=dev_ep_counts, ep_ord_plies=dev_ep_plies,
        max_per_episode=8, min_ply_spacing=4, high_cost_only=False,
        sampling_category="dev_teacher", split="dev-full-512",
        row_id_prefix="dev-full-512", start_row_index=len(dev_rows), salt="hc-dev512-teacher-v1",
    )
    dev_rows.extend(t_dev_sel)
    if len(dev_rows) != 512 or Counter(r["stage"] for r in dev_rows) != {"early": 224, "middle": 192, "late": 96}:
        raise RuntimeError(f"Failed to construct exact 512 dev set: got {Counter(r['stage'] for r in dev_rows)}")
    if len({r["episode_id"] for r in dev_rows}) < 64:
        raise RuntimeError(f"dev-512 has fewer than 64 episodes: {len({r['episode_id'] for r in dev_rows})}")

    # Re-index dev_rows cleanly and select dev-fast-128 by board hash stratified (56 / 48 / 24)
    dev_full_512 = []
    for i, r in enumerate(dev_rows):
        rr = dict(r)
        rr["row_id"] = f"dev-full-512:{i:06d}"
        dev_full_512.append(rr)

    fast_quotas = {"early": 56, "middle": 48, "late": 24}
    dev_fast_128 = []
    dev_fast_indices = []
    for st in ("early", "middle", "late"):
        idxs = [i for i, r in enumerate(dev_full_512) if r["stage"] == st]
        idxs.sort(key=lambda i: identity(["hc-dev-fast-128-v1", dev_full_512[i]["board_sha256"]]))
        chosen = idxs[: fast_quotas[st]]
        dev_fast_indices.extend(chosen)
        for i in chosen:
            dev_fast_128.append(dev_full_512[i])
    dev_fast_indices.sort()
    dev_fast_128 = [dev_full_512[i] for i in dev_fast_indices]

    # 3. Collect new 16k training boards (Teacher 8,000 + S0 ordinary 4,800 + S0 high-cost 3,200)
    print("[data] Collecting train-16k teacher episodes on CPU...", flush=True)
    t0_tr_t = time.perf_counter()
    # 360 teacher episodes (~15 spaced early boards/ep -> >5,000 early boards, plenty for exact 4,000 early + 3,200 mid + 800 late + backfill!)
    tr_t_seeds = list(range(SEED_RANGES["train_teacher"][0], SEED_RANGES["train_teacher"][0] + 360))
    tr_t_eps = collect_teacher_episodes(
        tr_t_seeds, teacher_dir=teacher_dir, workers=workers, collection_log=collection_log, run_id=run_id, split_tag="train",
        raw_cache_dir=raw_cache_dir, watch=watch, watch_offset=128, watch_total=808,
    )
    tr_t_seconds = time.perf_counter() - t0_tr_t
    print(f"[data] Collected {len(tr_t_eps)} teacher train episodes in {tr_t_seconds:.1f}s", flush=True)

    # Collect S0 train episodes in chunks until quotas met or reasonable cap (320 games)
    print("[data] Collecting train-16k S0 episodes on GPU (dynamic refill batch=32)...", flush=True)
    t0_tr_s0 = time.perf_counter()
    tr_s0_eps: list[dict[str, Any]] = []
    s0_cursor = SEED_RANGES["train_s0"][0]
    s0_max_games = 320
    s0_batch = 320  # single continuous dynamic refill pass for max GPU utilization, persisting every 32 episodes!

    while len(tr_s0_eps) < s0_max_games:
        next_seeds = list(range(s0_cursor, s0_cursor + s0_batch))
        s0_cursor += s0_batch
        new_eps = collect_s0_episodes(
            next_seeds, base_dir=base_dir, s0_dir=s0_dir, teacher_dir=teacher_dir,
            batch_games=32, label_workers=workers, collection_log=collection_log, run_id=run_id, split_tag="train",
            raw_cache_dir=raw_cache_dir, watch=watch, watch_offset=488 + len(tr_s0_eps), watch_total=808,
        )
        tr_s0_eps.extend(new_eps)
        # Check rough candidate availability (ignoring D4 dupes for fast check)
        avail_hc = Counter(r["stage"] for ep in tr_s0_eps for r in ep["records"] if is_high_cost(r))
        avail_ord = Counter(r["stage"] for ep in tr_s0_eps for r in ep["records"] if not is_high_cost(r))
        print(
            f"[data] S0 games={len(tr_s0_eps)}: ord={dict(avail_ord)}, high_cost={dict(avail_hc)} "
            f"(elapsed {time.perf_counter() - t0_tr_s0:.1f}s)",
            flush=True,
        )
        # Check if we have comfortable headroom for early/mid ordinary (2400/1600), early/mid high-cost (1600/1600), and late (800)
        # With spacing=4 on ordinary, need ~4.5x raw ordinary rows, ~1.3x high-cost rows
        have_core = (
            avail_ord["early"] >= 11000
            and avail_ord["middle"] >= 7500
            and avail_hc["early"] >= 2100
            and avail_hc["middle"] >= 2100
        )
        have_late = avail_ord["late"] >= 3500
        if have_core and have_late:
            break
        if have_core and len(tr_s0_eps) >= 256 and avail_ord["late"] < 400:
            # S0 rarely reaches 512; stop at 256 games if late supply is very low (<400 raw after 256 games)
            print("[data] S0 late-stage yield is sparse; stopping S0 rollout at 256 games and recording shortfall.", flush=True)
            break

    tr_s0_seconds = time.perf_counter() - t0_tr_s0

    # Select new 16,000 boards obeying:
    # 1) Build ordinary pool FIRST, then allocate high-cost separately; each board selected at most once.
    # 2) Proportional 4k (for 8k) + remaining 12k (for 20k) so 4k ⊂ 8k ⊂ 20k!
    tr_ep_counts: Counter = Counter()
    tr_ep_plies: dict[str, list[int]] = defaultdict(list)

    t_ord_all, t_ord_short, dup1 = _select_from_episodes(
        tr_t_eps, {"early": 4000, "middle": 3200, "late": 800},
        seen_d4=seen_all_d4, ep_counts=tr_ep_counts, ep_ord_plies=tr_ep_plies,
        max_per_episode=128, min_ply_spacing=4, high_cost_only=False,
        sampling_category="teacher_ordinary", split="train-new",
        row_id_prefix="train-new-t", start_row_index=0, salt="hc-train16k-t-ord-v1",
    )
    s0_ord_all, s0_ord_short, dup2 = _select_from_episodes(
        tr_s0_eps, {"early": 2400, "middle": 1600, "late": 800},
        seen_d4=seen_all_d4, ep_counts=tr_ep_counts, ep_ord_plies=tr_ep_plies,
        max_per_episode=128, min_ply_spacing=4, high_cost_only=False,
        sampling_category="s0_ordinary", split="train-new",
        row_id_prefix="train-new-s0o", start_row_index=0, salt="hc-train16k-s0-ord-v1",
    )
    s0_hc_all, s0_hc_short, dup3 = _select_from_episodes(
        tr_s0_eps, {"early": 1600, "middle": 1600, "late": 0},
        seen_d4=seen_all_d4, ep_counts=tr_ep_counts, ep_ord_plies=tr_ep_plies,
        max_per_episode=128, min_ply_spacing=1, high_cost_only=True,
        sampling_category="s0_high_cost", split="train-new",
        row_id_prefix="train-new-s0h", start_row_index=0, salt="hc-train16k-s0-hc-v1",
    )

    quota_shortfalls: dict[str, Any] = {
        "teacher_ordinary": t_ord_short,
        "s0_ordinary": s0_ord_short,
        "s0_high_cost": s0_hc_short,
    }
    backfill_rows: list[dict[str, Any]] = []
    # If S0 late ordinary has a shortfall because S0 rarely reaches 512, backfill exact late shortfall from fresh teacher ordinary (recorded explicitly!)
    if s0_ord_short.get("late", 0) > 0:
        bf_late, bf_short, _ = _select_from_episodes(
            tr_t_eps, {"late": s0_ord_short["late"]},
            seen_d4=seen_all_d4, ep_counts=tr_ep_counts, ep_ord_plies=tr_ep_plies,
            max_per_episode=128, min_ply_spacing=4, high_cost_only=False,
            sampling_category="teacher_ordinary_late_backfill_for_s0_shortfall", split="train-new",
            row_id_prefix="train-new-bf", start_row_index=0, salt="hc-train16k-bf-late-v1",
        )
        backfill_rows.extend(bf_late)
        quota_shortfalls["backfill_late_from_teacher"] = {"filled": len(bf_late), "remaining_shortfall": bf_short}
    # If any other small shortfall occurred, log it and backfill from teacher ordinary of same stage (never duplicate!)
    for src_name, short_dict in (("s0_ordinary", s0_ord_short), ("s0_high_cost", s0_hc_short)):
        for st in ("early", "middle"):
            if short_dict.get(st, 0) > 0:
                bf_st, bf_st_short, _ = _select_from_episodes(
                    tr_t_eps, {st: short_dict[st]},
                    seen_d4=seen_all_d4, ep_counts=tr_ep_counts, ep_ord_plies=tr_ep_plies,
                    max_per_episode=128, min_ply_spacing=4, high_cost_only=False,
                    sampling_category=f"teacher_ordinary_{st}_backfill_for_{src_name}", split="train-new",
                    row_id_prefix="train-new-bf", start_row_index=len(backfill_rows), salt=f"hc-train16k-bf-{src_name}-{st}",
                )
                backfill_rows.extend(bf_st)
                quota_shortfalls[f"backfill_{src_name}_{st}"] = {"filled": len(bf_st), "remaining_shortfall": bf_st_short}

    # Partition each category × stage proportionally: first 1/4 goes to train-8k, remaining 3/4 to train-20k!
    all_new = t_ord_all + s0_ord_all + s0_hc_all + backfill_rows
    by_cat_stage: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_new:
        by_cat_stage[(r["sampling_category"], r["stage"])].append(r)

    first_4k: list[dict[str, Any]] = []
    next_12k: list[dict[str, Any]] = []
    for key in sorted(by_cat_stage.keys()):
        bucket = sorted(by_cat_stage[key], key=lambda r: identity(["hc-8k-split-v1", r["board_sha256"]]))
        n_8k = len(bucket) // 4
        first_4k.extend(bucket[:n_8k])
        next_12k.extend(bucket[n_8k:])
    # Adjust rounding if first_4k != 4000 (e.g. if backfill split had odd counts)
    while len(first_4k) < 4000 and next_12k:
        first_4k.append(next_12k.pop(0))
    while len(first_4k) > 4000:
        next_12k.insert(0, first_4k.pop())

    # Sort deterministically by board_sha256 within each block and assign final stable row_ids
    first_4k.sort(key=lambda r: identity(["hc-order-8k-v1", r["board_sha256"]]))
    next_12k.sort(key=lambda r: identity(["hc-order-20k-v1", r["board_sha256"]]))

    for i, r in enumerate(first_4k):
        r["row_id"] = f"train-8000:{4000 + i:06d}"
        r["split"] = "train-8000"
    for i, r in enumerate(next_12k):
        r["row_id"] = f"train-20000:{8000 + i:06d}"
        r["split"] = "train-20000"

    train_8k = train_4k + first_4k
    train_20k = train_8k + next_12k

    # Strict isolation & nested subset checks
    train_seeds = {r["episode_seed"] for r in train_20k}
    dev_seeds = {r["episode_seed"] for r in dev_full_512}
    hist_dev_seeds = {r["episode_seed"] for r in dev_hist_256}
    gameplay_seeds = set(range(SEED_RANGES["gameplay_screen_10"][0], SEED_RANGES["gameplay_confirm_30"][1] + 1))

    train_d4 = {r["d4_sha256"] for r in train_20k}
    dev_d4 = {r["d4_sha256"] for r in dev_full_512}

    assert len(train_seeds & dev_seeds) == 0, "Train/Dev seed overlap!"
    assert len(train_seeds & final_test_seeds) == 0, "Train/FinalTest seed overlap!"
    assert len(dev_seeds & final_test_seeds) == 0, "Dev/FinalTest seed overlap!"
    assert len(gameplay_seeds & final_test_seeds) == 0, "Gameplay/FinalTest seed overlap!"
    assert len(train_d4 & dev_d4) == 0, "Train/Dev D4 overlap!"
    assert len(train_d4 & hist_d4) == 0, "Train/HistDev D4 overlap!"
    assert len(dev_d4 & hist_d4) == 0, "Dev/HistDev D4 overlap!"
    assert len(train_4k) == 4000, f"Expected 4000 train_4k, got {len(train_4k)}"
    assert len(train_8k) == 8000, f"Expected 8000 train_8k, got {len(train_8k)}"
    assert len(train_20k) == 20000, f"Expected 20000 train_20k, got {len(train_20k)}"
    assert [r["board_sha256"] for r in train_8k[:4000]] == [r["board_sha256"] for r in train_4k], "4k not prefix of 8k"
    assert [r["board_sha256"] for r in train_20k[:8000]] == [r["board_sha256"] for r in train_8k], "8k not prefix of 20k"

    # Write all JSONL files atomically
    files_to_write = {
        "train-4000.jsonl": train_4k,
        "train-8000.jsonl": train_8k,
        "train-20000.jsonl": train_20k,
        "dev-full-512.jsonl": dev_full_512,
        "dev-fast-128.jsonl": dev_fast_128,
        "dev-historical-256.jsonl": dev_hist_256,
        "train-probe-128.jsonl": train_probe_128,
    }
    file_digests = {}
    row_identities = {}
    for fname, rows in files_to_write.items():
        p = data_dir / fname
        _atomic_jsonl(p, rows)
        file_digests[fname] = digest(p)
        row_identities[fname] = identity([r["board_sha256"] for r in rows])

    t_manifest = json.loads((teacher_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": now_iso(),
        "total_preparation_seconds": time.perf_counter() - t_start,
        "phase_timings": {
            "dev_collection_and_label_seconds": dev_collect_seconds,
            "train_teacher_collection_seconds": tr_t_seconds,
            "train_s0_collection_and_label_seconds": tr_s0_seconds,
        },
        "teacher_identity": {
            "source": "nneonneo/2048-ai",
            "revision": t_manifest["revision"],
            "depth": 3,
            "chance_cutoff": t_manifest["chance_cutoff"],
            "tie_range_fraction": 0.01,
            "dll_sha256": t_manifest["dll_sha256"],
        },
        "seed_namespaces": SEED_RANGES,
        "collected_episodes": {
            "dev_teacher": len(dev_t_eps),
            "dev_s0": len(dev_s0_eps),
            "train_teacher": len(tr_t_eps),
            "train_s0": len(tr_s0_eps),
            "train_s0_max_tiles": dict(Counter(ep["max_tile"] for ep in tr_s0_eps)),
        },
        "quota_shortfalls": quota_shortfalls,
        "duplicates_excluded": dup1 + dup2 + dup3,
        "nested_membership_verified": {
            "train_4k_subset_of_8k": True,
            "train_8k_subset_of_20k": True,
            "dev_fast_128_subset_of_dev_full_512": True,
            "dev_fast_128_indices_in_512": dev_fast_indices,
            "train_probe_128_hard_orig_indices": probe_hard_idx,
            "train_probe_128_ord_orig_indices": probe_ord_idx,
        },
        "isolation_verification": {
            "train_dev_seed_intersection": len(train_seeds & dev_seeds),
            "train_dev_d4_intersection": len(train_d4 & dev_d4),
            "train_hist_dev_d4_intersection": len(train_d4 & hist_d4),
            "dev_hist_dev_d4_intersection": len(dev_d4 & hist_d4),
            "train_final_test_seed_intersection": len(train_seeds & final_test_seeds),
            "dev_final_test_seed_intersection": len(dev_seeds & final_test_seeds),
            "gameplay_final_test_seed_intersection": len(gameplay_seeds & final_test_seeds),
            "final_test_seed_identity": FINAL_TEST_IDENTITY,
            "final_test_seeds_used": 0,
        },
        "splits": {
            "train-4000": summarize_dataset(train_4k, orig_count=4000),
            "train-8000": summarize_dataset(train_8k, orig_count=4000),
            "train-20000": summarize_dataset(train_20k, orig_count=4000),
            "dev-full-512": summarize_dataset(dev_full_512),
            "dev-fast-128": summarize_dataset(dev_fast_128),
            "dev-historical-256": summarize_dataset(dev_hist_256),
            "train-probe-128": summarize_dataset(train_probe_128),
        },
        "files_sha256": file_digests,
        "row_identities": row_identities,
        "legacy_inputs_verified": {
            "orig_4k_sha256": ORIG_4K_SHA256,
            "hist_256_sha256": HIST_256_SHA256,
        },
    }
    write(manifest_path, manifest)
    print(f"[data] Finished dataset preparation in {manifest['total_preparation_seconds']:.1f}s", flush=True)
    return manifest

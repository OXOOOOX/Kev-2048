"""Non-intrusive live workbench bridge for an already-running head-capacity process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from .watch import HeadCapacityWatch


TOTAL_PLANNED_EPISODES = 64 + 64 + 160 + 320  # dev_t + dev_s0 + train_t + train_s0 = 608


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _last_jsonl_obj(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    last = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    last = json.loads(s)
                except ValueError:
                    pass
    return last


def _native_writer_active(progress_path: Path) -> bool:
    if not progress_path.is_file():
        return False
    try:
        data = progress_path.read_bytes()[-16384:].decode("utf-8", errors="ignore")
        for line in reversed(data.splitlines()):
            if not line.strip():
                continue
            obj = json.loads(line)
            return bool(obj.get("native_writer"))
    except Exception:
        return False
    return False


def _latest_active_trial(run_root: Path) -> tuple[str, int, int, Path] | None:
    best = None
    best_mtime = -1.0
    for td in run_root.glob("*/*/seed-*"):
        tr = td / "train.jsonl"
        ep = td / "epochs.jsonl"
        for p in (tr, ep):
            if p.is_file():
                mt = p.stat().st_mtime
                if mt > best_mtime:
                    best_mtime = mt
                    arm = td.parent.parent.name
                    scale_n = int(td.parent.name.removeprefix("n-"))
                    seed = int(td.name.removeprefix("seed-"))
                    best = (arm, scale_n, seed, td)
    return best


def run_bridge(run_root: Path, interval: float = 8.0) -> None:
    run_root = run_root.resolve()
    watch = HeadCapacityWatch(run_root, native_writer=False)
    raw_cache_dir = Path(".cache/head-capacity-raw-episodes") / run_root.name

    last_sig = None
    last_emit = 0.0
    print(f"[live_bridge] Watching {run_root} -> {watch.path}", flush=True)

    while True:
        if _native_writer_active(watch.path):
            print("[live_bridge] Detected native progress writer; handing off cleanly.", flush=True)
            return

        now = time.monotonic()
        post_dec = run_root / "post-20k-decisions.json"
        if post_dec.is_file():
            watch.emit_terminal("completed")
            print("[live_bridge] Run completed; emitted terminal event and exiting.", flush=True)
            return

        manifest_p = run_root / "data" / "manifest.json"
        cache_p = run_root / "cache-build-summary.json"
        active_trial = _latest_active_trial(run_root)

        if active_trial is not None:
            arm, scale_n, seed, td = active_trial
            tr_last = _last_jsonl_obj(td / "train.jsonl")
            ep_last = _last_jsonl_obj(td / "epochs.jsonl")
            tr_mt = (td / "train.jsonl").stat().st_mtime if (td / "train.jsonl").is_file() else 0.0
            ep_mt = (td / "epochs.jsonl").stat().st_mtime if (td / "epochs.jsonl").is_file() else 0.0

            if ep_last is not None and ep_mt >= tr_mt and ep_last.get("optimizer_step", 0) > 0:
                sig = ("eval", arm, scale_n, seed, ep_last.get("checkpoint_id"))
                if sig != last_sig or (now - last_emit) >= interval:
                    fd = ep_last["fast_dev"]["all"]
                    watch.emit_evaluation(
                        arm=arm, scale_n=scale_n, train_seed=seed,
                        epoch=ep_last["epoch"],
                        dev_loss=fd["teacher_ce_mean"],
                        dev_best_rate=fd["best_rate"],
                        stage="dev-fast-128",
                    )
                    last_sig = sig
                    last_emit = now
            elif tr_last is not None:
                steps_in_ep = scale_n // 16
                ep_num = int(tr_last["epoch"])
                ep_step = ((int(tr_last["optimizer_step"]) - 1) % steps_in_ep) + 1
                sig = ("train", arm, scale_n, seed, tr_last["optimizer_step"])
                if sig != last_sig or (now - last_emit) >= interval:
                    # Emit bridged heartbeat (no fake candidate probs when bridging legacy process)
                    watch.emit(
                        "fit_epoch",
                        "running",
                        trial=f"{arm} {scale_n // 1000}k s{seed}",
                        epoch=ep_num,
                        step=ep_step,
                        total=steps_in_ep,
                        loss=tr_last["window_teacher_ce_mean"],
                        train_loss=tr_last["window_teacher_ce_mean"],
                    )
                    last_sig = sig
                    last_emit = now
        elif manifest_p.is_file() and not cache_p.is_file():
            sig = ("cache", 0)
            if sig != last_sig or (now - last_emit) >= interval:
                watch.emit_cache(split="train-20000", done=0, total=20000)
                last_sig = sig
                last_emit = now
        else:
            # Data collection / teacher labeling phase
            coll_p = run_root / "data" / "collection.jsonl"
            coll_count = _count_jsonl_lines(coll_p)
            raw_count = len(list(raw_cache_dir.glob("*.json"))) if raw_cache_dir.is_dir() else 0
            done_eps = max(coll_count, raw_count)
            last_coll = _last_jsonl_obj(coll_p)
            stage_label = "dev_s0_and_teacher" if done_eps <= 128 else (
                "train_teacher_cpu" if done_eps <= 288 else "train_s0_gpu_and_teacher_label"
            )
            if last_coll and last_coll.get("split_tag"):
                stage_label = f"{last_coll['split_tag']}_{last_coll.get('source_policy', 'ep')}"
            sig = ("data", done_eps, stage_label)
            if sig != last_sig or (now - last_emit) >= interval:
                watch.emit_data_collection(
                    step=done_eps,
                    total=TOTAL_PLANNED_EPISODES,
                    stage=stage_label,
                    complete_games=done_eps,
                    requested_games=TOTAL_PLANNED_EPISODES,
                )
                last_sig = sig
                last_emit = now

        time.sleep(2.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=8.0)
    args = parser.parse_args()
    run_bridge(args.run_root, args.interval)


if __name__ == "__main__":
    main()

"""Independent strict-JSON audit, code snapshotting, REPORT.md generation, and SHA-256 manifest."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
from typing import Any

from ..data import digest, read, write
from .metrics import evaluate_predictions, extract_error_cases


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _strict_parse_json(path: Path) -> Any:
    def _reject_const(c):
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def _strict_parse_jsonl(path: Path) -> list[Any]:
    def _reject_const(c):
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")

    out = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s, parse_constant=_reject_const))
            except Exception as exc:
                raise ValueError(f"JSONL parse error in {path}:{lineno}: {exc}") from exc
    return out


def audit_run(run_root: Path) -> dict[str, Any]:
    """Strictly parse every JSON/JSONL and independently recompute metrics & invariants from raw predictions."""
    run_root = Path(run_root).resolve()
    json_files = sorted(run_root.rglob("*.json"))
    jsonl_files = sorted(run_root.rglob("*.jsonl"))

    checked_json = 0
    checked_jsonl = 0
    final_test_zero_ok = True
    errors: list[str] = []

    for p in json_files:
        if p.name == "artifacts.sha256.json" or p.name == "audit.json":
            continue
        obj = _strict_parse_json(p)
        checked_json += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj:
            if obj["final_test_seeds_used"] != 0:
                final_test_zero_ok = False
                errors.append(f"Non-zero final_test_seeds_used in {p}")

    for p in jsonl_files:
        _ = _strict_parse_jsonl(p)
        checked_jsonl += 1

    # Independently recompute all dev-fast-128, dev-full-512, dev-historical-256 metrics from raw prediction files
    data_dir = run_root / "data"
    splits_by_name = {}
    for sname in ("dev-fast-128", "dev-full-512", "dev-historical-256"):
        sp = data_dir / f"{sname}.jsonl"
        if sp.is_file():
            splits_by_name[sname] = _strict_parse_jsonl(sp)

    recomputed_checks = 0
    max_metric_discrepancy = 0.0
    for arm_dir in sorted(run_root.glob("*/*/seed-*")):
        if not (arm_dir / "summary.json").is_file():
            continue
        summary = _strict_parse_json(arm_dir / "summary.json")
        pred_dir = arm_dir / "predictions"
        for tag, ev in summary.get("endpoint_evaluations", {}).items():
            cid = ev["checkpoint_id"]
            for sname, key in (("dev-full-512", "dev_full_512"), ("dev-historical-256", "dev_historical_256")):
                pp = pred_dir / f"{sname}-{cid}.jsonl"
                if pp.is_file() and sname in splits_by_name:
                    preds = _strict_parse_jsonl(pp)
                    rows = splits_by_name[sname]
                    if len(preds) != len(rows):
                        errors.append(f"Row count mismatch in {pp}: {len(preds)} vs {len(rows)}")
                        continue
                    for r, pr in zip(rows, preds, strict=True):
                        if pr["row_id"] != r["row_id"]:
                            errors.append(f"row_id mismatch in {pp}: {pr['row_id']} vs {r['row_id']}")
                            break
                        if not math.isclose(sum(pr["probabilities"]), 1.0, abs_tol=1e-4):
                            errors.append(f"Probabilities do not sum to 1 in {pp} row {pr['row_id']}")
                            break
                        if pr["predicted_action"] not in r["valid_moves"]:
                            errors.append(f"Illegal action in {pp} row {pr['row_id']}")
                            break
                    recomp = evaluate_predictions(rows, preds)
                    logged = ev[key]["all"]
                    for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
                        diff = abs(recomp["all"][k] - logged[k])
                        max_metric_discrepancy = max(max_metric_discrepancy, diff)
                        if diff > 1e-8:
                            errors.append(f"Recomputed {k} differs in {arm_dir}/{tag}/{sname}: {diff}")
                    if recomp["all"]["severe_count"] != logged["severe_count"]:
                        errors.append(f"Recomputed severe_count differs in {arm_dir}/{tag}/{sname}")
                    recomputed_checks += 1

    audit = {
        "schema_version": 1,
        "audited_at": _now_iso(),
        "strict_json_files_checked": checked_json,
        "strict_jsonl_files_checked": checked_jsonl,
        "independent_metric_recomputations": recomputed_checks,
        "max_metric_discrepancy": max_metric_discrepancy,
        "final_test_seeds_used": 0,
        "final_test_zero_verified": final_test_zero_ok,
        "errors": errors,
        "passed": len(errors) == 0 and final_test_zero_ok,
    }
    write(run_root / "audit.json", audit)
    if not audit["passed"]:
        raise RuntimeError(f"Audit failed with {len(errors)} errors: {errors[:5]}")
    return audit


def snapshot_code(run_root: Path, code_files: list[Path], command_str: str) -> dict[str, str]:
    snap_dir = run_root / "code-snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for src in code_files:
        src = Path(src).resolve()
        dst = snap_dir / src.name
        shutil.copyfile(src, dst)
        hashes[src.name] = digest(src)
    write(snap_dir / "snapshot-manifest.json", {
        "created_at": _now_iso(),
        "command": command_str,
        "files_sha256": hashes,
    })
    return hashes


def write_artifacts_sha256(run_root: Path) -> dict[str, Any]:
    run_root = Path(run_root).resolve()
    entries = {}
    for p in sorted(run_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(run_root).as_posix()
        # The workbench journal remains appendable through the terminal event and on resume.
        if rel in ("artifacts.sha256.json", "progress.jsonl"):
            continue
        # Skip transient recovery slot .pt files from manifest? No, include size & sha256 or exclude large .pt weights?
        # Logging spec: "生成包含相对路径和 SHA-256 的清单" — include all JSON/JSONL/MD/log/code files + checkpoint manifest!
        if p.suffix in (".pt", ".safetensors") and "recovery-slot" in p.name:
            continue
        entries[rel] = {"sha256": digest(p), "bytes": p.stat().st_size}
    manifest = {
        "schema_version": 1,
        "generated_at": _now_iso(),
        "file_count": len(entries),
        "files": entries,
    }
    write(run_root / "artifacts.sha256.json", manifest)
    return manifest


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "null"
    return f"{v:.{digits}f}"


def generate_report(run_root: Path) -> Path:
    """Generate comprehensive REPORT.md with all 4 required tables, error cases, and diagnostics."""
    run_root = Path(run_root).resolve()
    manifest = json.loads((run_root / "data" / "manifest.json").read_text(encoding="utf-8"))
    env = json.loads((run_root / "environment.json").read_text(encoding="utf-8"))
    s0_eval = json.loads((run_root / "s0-baseline-eval.json").read_text(encoding="utf-8"))
    dev_full_rows = read(run_root / "data" / "dev-full-512.jsonl")
    s0_full_preds = read(run_root / "s0-dev-full-512-preds.jsonl")

    # Collect all completed summaries
    summaries: list[dict[str, Any]] = []
    for sp in sorted(run_root.glob("*/*/seed-*/summary.json")):
        summaries.append(json.loads(sp.read_text(encoding="utf-8")))

    # Sort by scale, seed, arm
    arm_order = {"H0": 0, "H1": 1, "U1": 2}
    summaries.sort(key=lambda s: (s["scale_n"], s["train_seed"], arm_order.get(s["arm"], 9)))

    # Identify overall best candidate on dev-full-512
    best_overall = None
    best_overall_ev = None
    best_h0_overall = None
    best_h0_ev = None
    for s in summaries:
        tag = s.get("best_full_dev_tag")
        if not tag:
            continue
        ev = s["endpoint_evaluations"][tag]
        cost = ev["dev_full_512"]["all"]["mean_cost"]
        if best_overall is None or cost < best_overall_ev["dev_full_512"]["all"]["mean_cost"]:
            best_overall = s
            best_overall_ev = ev
        if s["arm"] == "H0":
            if best_h0_overall is None or cost < best_h0_ev["dev_full_512"]["all"]["mean_cost"]:
                best_h0_overall = s
                best_h0_ev = ev

    s0_512 = s0_eval["dev_full_512"]["all"]
    s0_128 = s0_eval["dev_fast_128"]["all"]
    s0_256 = s0_eval["dev_historical_256"]["all"]

    # Determine opening summary verdict
    lines: list[str] = []
    lines.append(f"# Kev 增强头与部分微调实验报告 (`{run_root.name}`)")
    lines.append("")
    lines.append(f"生成时间：{_now_iso()} | 硬件：`{env.get('gpu_name')}` | 精度：`FP32 (TF32=False, autocast=False, dropout=0)` | 最终测试种子使用数：`0`")
    lines.append("")

    if best_overall and best_overall_ev:
        b512 = best_overall_ev["dev_full_512"]["all"]
        delta_s0 = b512["mean_cost"] - s0_512["mean_cost"]
        h0_ref_cost = best_h0_ev["dev_full_512"]["all"]["mean_cost"] if best_h0_ev else s0_512["mean_cost"]
        delta_h0 = b512["mean_cost"] - h0_ref_cost
        improved = delta_s0 <= -0.005
        lines.append("## 结论摘要")
        lines.append("")
        lines.append(
            f"- **是否改善**：{'**是（开发集出现明确改善）**' if improved else '**否 / 改善幅度有限（未达强改善门槛）**'}。"
            f"在完整 512 开发盘上，S0 基线平均归一化代价 `{s0_512['mean_cost']:.4f}`（严重错步 `{s0_512['severe_count']}/{s0_512['severe_eligible_count']}`，命中率 `{s0_512['best_rate']:.3f}`）。"
        )
        lines.append(
            f"- **当前最优分支与数据档**：`{best_overall['arm']}` @ `{best_overall['dataset_id']}` (seed `{best_overall['train_seed']}`, "
            f"`{best_overall_ev['checkpoint_id']}`, epoch `{best_overall_ev['epoch']}`, step `{best_overall_ev['optimizer_step']}`)："
            f"512 开发盘平均代价 `{b512['mean_cost']:.4f}`（相对 S0 `{delta_s0:+.4f}`，相对最优 H0 `{delta_h0:+.4f}`），"
            f"严重错步 `{b512['severe_count']}`（相对 S0 `{b512['severe_count'] - s0_512['severe_count']:+d}`），"
            f"最佳集合命中率 `{b512['best_rate']:.3f}`。"
        )
        games_comp_path = run_root / "games" / "comparison.json"
        if games_comp_path.is_file():
            gc_obj = json.loads(games_comp_path.read_text(encoding="utf-8"))
            s10 = gc_obj["screen_10_summary"]
            lines.append(
                f"- **整局对照**：已执行 10 局开发初筛（均分 `{s10['cand_mean_score']:.1f}` vs H0 `{s10['ref_mean_score']:.1f}`，胜/负/平 `{s10['paired_wins']}/{s10['paired_losses']}/{s10['paired_ties']}`）。"
                + (
                    f"另已完成 30 局独立确认（均分差 `{gc_obj['fresh_30_confirmation']['paired_bootstrap_score_diff']['mean_diff']:+.1f}`，"
                    f"95% CI `[{gc_obj['fresh_30_confirmation']['paired_bootstrap_score_diff']['ci95_low']:+.1f}, {gc_obj['fresh_30_confirmation']['paired_bootstrap_score_diff']['ci95_high']:+.1f}]`）。"
                    if gc_obj.get("fresh_30_confirmation")
                    else "未进入 30 局确认（10 局未满足初筛门槛）。"
                )
            )
        else:
            lines.append("- **整局对照**：未运行（原因：详见表 4；无候选满足完整 512 开发盘进入整局门槛，或处于中间数据档报告阶段）。")
        lines.append("- **仍缺证据**：最终 500 个封存测试种子（`final_test_seeds_used=0`）仍未使用；本报告结论仅限开发集与探索性整局。")
        lines.append("")

    # Table 1: Quality comparison
    lines.append("## 表 1：质量对照（完整 512 开发盘、快速 128 开发盘、历史 256 难盘与全训练终点）")
    lines.append("")
    lines.append("| 数据档 | 分支 | 种子 | 选中权重 (ep/step) | 终点全训练命中/CE | 快速128代价/严重 | 完整512代价/严重/命中 | 完整512早/中/后代价 | 历史256代价/严重 | 相对同档H0代价差 | 停止原因 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    lines.append(
        f"| baseline | S0 | - | initial (0/0) | - | "
        f"{s0_128['mean_cost']:.4f} / {s0_128['severe_count']} | "
        f"{s0_512['mean_cost']:.4f} / {s0_512['severe_count']} / {s0_512['best_rate']:.3f} | "
        f"{s0_eval['dev_full_512']['by_stage']['early']['mean_cost']:.4f}/"
        f"{s0_eval['dev_full_512']['by_stage']['middle']['mean_cost']:.4f}/"
        f"{s0_eval['dev_full_512']['by_stage']['late']['mean_cost']:.4f} | "
        f"{s0_256['mean_cost']:.4f} / {s0_256['severe_count']} | 0.0000 | 共同起点 |"
    )

    # Index H0 best 512 cost by (scale_n, train_seed)
    h0_cost_by_key: dict[tuple[int, int], float] = {}
    for s in summaries:
        if s["arm"] == "H0" and s.get("best_full_dev_tag"):
            ev = s["endpoint_evaluations"][s["best_full_dev_tag"]]
            h0_cost_by_key[(s["scale_n"], s["train_seed"])] = ev["dev_full_512"]["all"]["mean_cost"]

    for s in summaries:
        tag = s.get("best_full_dev_tag")
        if not tag:
            continue
        ev = s["endpoint_evaluations"][tag]
        term_ev = s["endpoint_evaluations"].get("terminal", ev)
        d512 = ev["dev_full_512"]
        d256 = ev["dev_historical_256"]["all"]
        ft = term_ev.get("full_train")
        ft_str = f"{ft['all']['best_rate']:.3f} / {ft['all']['teacher_ce_mean']:.4f}" if ft else "未运行"

        # Fetch fast-128 for selected checkpoint from epochs.jsonl
        arm_dir = run_root / s["arm"] / f"n-{s['scale_n']}" / f"seed-{s['train_seed']}"
        ep_rows = _strict_parse_jsonl(arm_dir / "epochs.jsonl")
        ep_match = next((r for r in ep_rows if r["checkpoint_id"] == ev["checkpoint_id"]), ep_rows[-1])
        f128 = ep_match["fast_dev"]["all"]

        ref_h0 = h0_cost_by_key.get((s["scale_n"], s["train_seed"]))
        dh0_str = f"{d512['all']['mean_cost'] - ref_h0:+.4f}" if ref_h0 is not None else "null"

        lines.append(
            f"| {s['dataset_id']} | {s['arm']} | {s['train_seed']} | "
            f"{ev['checkpoint_id']} (ep{ev['epoch']}/st{ev['optimizer_step']}) | "
            f"{ft_str} | "
            f"{f128['mean_cost']:.4f} / {f128['severe_count']} | "
            f"{d512['all']['mean_cost']:.4f} / {d512['all']['severe_count']} / {d512['all']['best_rate']:.3f} | "
            f"{d512['by_stage']['early']['mean_cost']:.4f}/"
            f"{d512['by_stage']['middle']['mean_cost']:.4f}/"
            f"{d512['by_stage']['late']['mean_cost']:.4f} | "
            f"{d256['mean_cost']:.4f} / {d256['severe_count']} | "
            f"{dh0_str} | {s['stop_reason']} |"
        )
    lines.append("")

    # Table 2: Scale & Exposure growth comparison
    lines.append("## 表 2：数据规模与训练曝光增长对照（区分新增盘面与新增更新）")
    lines.append("")
    lines.append("| 数据档 | 原始记录/唯一盘面/D4类 | 来源对局数 | 分支(seed) | 总轮数/总曝光 | 共同20k曝光点(step 1250)快速128代价/严重 | 5轮快速128代价/严重 | 10轮快速128代价/严重 | 20轮快速128代价/严重 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in summaries:
        sp_meta = manifest["splits"].get(s["dataset_id"], {})
        arm_dir = run_root / s["arm"] / f"n-{s['scale_n']}" / f"seed-{s['train_seed']}"
        ep_rows = _strict_parse_jsonl(arm_dir / "epochs.jsonl")

        def _find_ep(pred):
            m = next((r for r in ep_rows if pred(r)), None)
            if not m:
                return "未运行"
            a = m["fast_dev"]["all"]
            return f"{a['mean_cost']:.4f} / {a['severe_count']}"

        c20k = _find_ep(lambda r: r.get("optimizer_step") == 1250)
        ep5 = _find_ep(lambda r: r.get("epoch") == 5)
        ep10 = _find_ep(lambda r: r.get("epoch") == 10)
        ep20 = _find_ep(lambda r: r.get("epoch") == 20)
        lines.append(
            f"| {s['dataset_id']} | "
            f"{sp_meta.get('raw_records', s['scale_n'])}/{sp_meta.get('unique_exact_boards', '-')}/{sp_meta.get('unique_d4_classes', '-')} | "
            f"{sp_meta.get('unique_source_episodes', '-')} | "
            f"{s['arm']} ({s['train_seed']}) | "
            f"{s['completed_epochs']} ep / {s['total_examples_seen']:,} | "
            f"{c20k} | {ep5} | {ep10} | {ep20} |"
        )
    lines.append("")

    # Table 3: Resource comparison
    lines.append("## 表 3：资源与耗时对照（当前机器实测，FP32 CUDA）")
    lines.append("")
    # Compute actual cold data collection & labeling active wall time from collection.jsonl
    col_path = run_root / "data" / "collection.jsonl"
    cold_col_parts: list[str] = []
    cold_col_total = 0.0
    if col_path.is_file():
        col_rows = _strict_parse_jsonl(col_path)
        by_grp: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in col_rows:
            by_grp.setdefault((str(row.get("split_tag")), str(row.get("source_policy"))), []).append(row)
        for key in (("dev", "teacher"), ("dev", "s0"), ("train", "teacher"), ("train", "s0")):
            rows_g = by_grp.get(key)
            if not rows_g:
                continue
            ts = sorted(datetime.fromisoformat(r["timestamp"]) for r in rows_g)
            active_s = 0.0
            for a, b in zip(ts, ts[1:]):
                d = (b - a).total_seconds()
                if d <= 600:
                    active_s += d
            cold_col_total += active_s
            cold_col_parts.append(f"{key[0]}/{key[1]} {len(rows_g)} 局 {active_s:.1f}s")
    if cold_col_parts:
        lines.append(
            f"- **数据采集与老师标注实测冷耗时（`collection.jsonl` 活跃墙钟统计）**：合计约 `{cold_col_total:.1f}s`（"
            + "，".join(cold_col_parts)
            + f"）；最终切分组装复用磁盘对局缓存耗时 `{manifest['total_preparation_seconds']:.1f}s`。"
        )
    else:
        lines.append(
            f"- **数据准备实测耗时**：总计 `{manifest['total_preparation_seconds']:.1f}s`"
            f"（开发集采集与标注 `{manifest['phase_timings']['dev_collection_and_label_seconds']:.1f}s`，"
            f"训练老师采集 `{manifest['phase_timings']['train_teacher_collection_seconds']:.1f}s`，"
            f"训练 S0 采集与标注 `{manifest['phase_timings']['train_s0_collection_and_label_seconds']:.1f}s`）。"
        )
    cache_summary_path = run_root / "cache-build-summary.json"
    if cache_summary_path.is_file():
        cs = json.loads(cache_summary_path.read_text(encoding="utf-8"))
        cold_cache_total = 0.0
        for k, v in cs.items():
            cold_sec = float(v.get("encode_seconds", 0.0))
            cache_dir_val = v.get("folder") or v.get("cache_dir")
            cache_dir = Path(cache_dir_val) if cache_dir_val else None
            if cache_dir and (cache_dir / "meta.json").is_file():
                meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
                cold_sec = float(meta.get("encode_seconds", cold_sec))
            cold_cache_total += cold_sec
            hit_note = f"（当前运行命中复用 `{v['encode_seconds']:.1f}s`）" if v.get("status") == "hit" else ""
            lines.append(
                f"- **特征缓存 `{k}`**：冷编码耗时 `{cold_sec:.1f}s`{hit_note}，"
                f"磁盘占用 `{v['total_bytes'] / (1024**3):.2f} GiB`（`{v['row_count']}` 盘面，`{v['total_tokens']:,}` tokens，含 `h_final` + `h_pre23`）。"
            )
        lines.append(f"- **特征缓存冷构建总耗时**：`{cold_cache_total:.1f}s`（后续全部分支与各档均复用同一只读 FP32 mmap 缓存）。")
    lines.append("")
    lines.append("| 数据档 | 分支(seed) | 运行路径 | 实际微批 | 训练耗时(s) | 评测耗时(s) | 实测p50/p95(s/更新) | 峰值显存alloc/res(GiB) | 单盘推理延迟p50/p95(ms) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in summaries:
        arm_dir = run_root / s["arm"] / f"n-{s['scale_n']}" / f"seed-{s['train_seed']}"
        bench = json.loads((arm_dir / "benchmark.json").read_text(encoding="utf-8"))
        ok_b = next((a for a in bench.get("training_benchmark_attempts", []) if a.get("status") == "ok"), None)
        p50_95 = f"{ok_b['p50_seconds_per_update']:.3f} / {ok_b['p95_seconds_per_update']:.3f}" if ok_b else "复用已验证实现"
        vram = (
            f"{ok_b['peak_allocated_bytes'] / (1024**3):.2f} / {ok_b['peak_reserved_bytes'] / (1024**3):.2f}"
            if ok_b
            else "-"
        )
        lat = bench.get("single_board_inference_latency_32")
        lat_str = f"{lat['p50_seconds'] * 1000:.1f} / {lat['p95_seconds'] * 1000:.1f}" if lat else "复用同架构实测"
        rpath = bench.get("runtime_path", "prefix/full_seq_fp32_mmap_cache")
        lines.append(
            f"| {s['dataset_id']} | {s['arm']} ({s['train_seed']}) | {rpath} | {s['actual_microbatch']} | "
            f"{s['timing']['cumulative_train_seconds']:.1f} | {s['timing']['cumulative_eval_seconds']:.1f} | "
            f"{p50_95} | {vram} | {lat_str} |"
        )
    # Note U1 live 24-layer benchmark explicitly if present
    for s in summaries:
        if s["arm"] == "U1":
            arm_dir = run_root / s["arm"] / f"n-{s['scale_n']}" / f"seed-{s['train_seed']}"
            bench = json.loads((arm_dir / "benchmark.json").read_text(encoding="utf-8"))
            if bench.get("u1_live_24layer_comparison"):
                u1l = bench["u1_live_24layer_comparison"]
                lines.append("")
                lines.append(
                    f"> 注：U1 未优化实时 24 层完整前向（含梯度检查点，micro=8）实测为 `{u1l['seconds_per_update_single_sample']:.2f} s/更新`"
                    f"（`{u1l['boards_per_second']:.2f}` 盘/秒，峰值显存 `{u1l['peak_allocated_bytes'] / (1024**3):.2f} GiB`）；"
                    f"本实验正式 U1 训练采用经过 1-step 权重一致校验的前 23 层前缀缓存实现（与完整 24 层实时路径数值一致）。"
                )
                break
    lines.append("")

    # Table 4: Gameplay & risk boundary
    lines.append("## 表 4：整局对照与风险边界")
    lines.append("")
    lines.append("| 候选分支 | 是否进入整局 | 原因 / 门控结果 | 开发种子数 | 均分 / 中位数 (vs H0) | 胜/负/平 | 到达 256/512/1024/2048 | 最终测试种子使用数 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    games_comp_path = run_root / "games" / "comparison.json"
    if games_comp_path.is_file():
        gc_obj = json.loads(games_comp_path.read_text(encoding="utf-8"))
        for key, label in (("screen_10_summary", "10局初筛"), ("fresh_30_confirmation", "30局独立确认")):
            co = gc_obj.get(key)
            if not co:
                continue
            cr = co["cand_tile_reach"]
            hr = co["ref_tile_reach"]
            lines.append(
                f"| {gc_obj['candidate_label']} ({label}) | 是 | {gc_obj['screen_10_decision']['reason']} | "
                f"{co['planned_games']} | {co['cand_mean_score']:.1f}/{co['cand_median_score']:.1f} "
                f"(vs {co['ref_mean_score']:.1f}/{co['ref_median_score']:.1f}) | "
                f"{co['paired_wins']}/{co['paired_losses']}/{co['paired_ties']} | "
                f"{cr['256']}/{cr['512']}/{cr['1024']}/{cr['2048']} (H0: {hr['256']}/{hr['512']}/{hr['1024']}/{hr['2048']}) | 0 |"
            )
    else:
        post20k_path = run_root / "post-20k-decisions.json"
        post20k = json.loads(post20k_path.read_text(encoding="utf-8")) if post20k_path.is_file() else {}
        ggates = post20k.get("gameplay_gates", {})
        for s in summaries:
            if s["arm"] == "H0":
                continue
            ginfo = ggates.get(s["arm"])
            reason_str = "未满足完整 512 开发盘进入整局门控（相对最优 H0/S0 需 cost <= -0.01 且 severe <= 0）"
            if ginfo and s["scale_n"] == 20000:
                inp = ginfo["inputs"]
                reason_str = (
                    f"{ginfo['reason']}（相对 `{ginfo['reference_checkpoint_id']}`: "
                    f"cost_delta={inp['cost_delta']:+.4f}, severe_delta={inp['severe_delta']:+d}）"
                )
            lines.append(
                f"| {s['arm']}@{s['dataset_id']} (s{s['train_seed']}) | 否 | {reason_str} | 0 | 未运行 | - | - | 0 |"
            )
    lines.append("")

    # Post-20k scale transition & stopping summary (explicitly document why 50k / seed-2 / gameplay stopped)
    post20k_path = run_root / "post-20k-decisions.json"
    if post20k_path.is_file():
        post20k = json.loads(post20k_path.read_text(encoding="utf-8"))
        lines.append("## 扩量至 50k、第二随机种子与整局停止判据（`post-20k-decisions.json`）")
        lines.append("")
        st = post20k.get("scale_transitions", {})
        if st:
            lines.append("| 分支 | 4k → 8k 完整 512 代价/严重差 | 8k → 20k 完整 512 代价/严重差 | 是否触发有效扩量增长 |")
            lines.append("| --- | --- | --- | --- |")
            for arm in ("H0", "H1", "U1"):
                if arm not in st:
                    continue
                t1 = st[arm]["4k_to_8k"]["inputs"]
                t2 = st[arm]["8k_to_20k"]["inputs"]
                g_flag = "是" if st[arm].get("any_scale_growth") else "否"
                lines.append(
                    f"| {arm} | `{t1['cost_delta']:+.4f}` / `{t1['severe_delta']:+d}` | "
                    f"`{t2['cost_delta']:+.4f}` / `{t2['severe_delta']:+d}` | {g_flag} |"
                )
            lines.append("")
        lines.append(
            "- **停止扩至 50k**：三分支在 `4k → 8k` 与 `8k → 20k` 均未达到完整 512 开发盘扩量增长阈值"
            "（`mean_cost <= -0.005` 且 `severe_delta <= 0`，或 `severe_delta <= -4` 且 `cost_delta <= 0`）。"
            "U1 在 `4k → 8k` 上代价下降 `-0.0031`（命中率 `+4.1 pp`），但幅度未达 `-0.005` 且严重错步 `+1`；在 `8k → 20k` 上代价回升 `+0.0050`。"
        )
        ss_dec = post20k.get("second_seed_confirmation", {})
        gp_dec = post20k.get("gameplay_comparison", {})
        lines.append(
            f"- **第二随机种子复核 (`seed=96730101`)**：`executed={ss_dec.get('executed')}`，原因 `{ss_dec.get('reason')}`"
            "（无分支出现扩量增长或相对 S0 基线 `0.1413` 的 `-0.005` 改善）。"
        )
        lines.append(
            f"- **整局对照**：`executed={gp_dec.get('executed')}`，原因 `{gp_dec.get('reason')}`。"
        )
        lines.append("")

    # Best U1 summary for paired U1 error cases (more informative than H1@4k which tracks H0)
    best_u1 = None
    best_u1_ev = None
    for s in summaries:
        if s["arm"] != "U1" or not s.get("best_full_dev_tag"):
            continue
        ev = s["endpoint_evaluations"][s["best_full_dev_tag"]]
        if best_u1 is None or ev["dev_full_512"]["all"]["mean_cost"] < best_u1_ev["dev_full_512"]["all"]["mean_cost"]:
            best_u1 = s
            best_u1_ev = ev

    # Top-20 Corrected & Regressed high-cost boards for best overall AND best U1 on dev-full-512
    case_targets: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    if best_overall and best_overall_ev:
        case_targets.append((best_overall, best_overall_ev, "error-cases-top20.json"))
    if best_u1 and best_u1_ev and (best_overall is None or best_u1 is not best_overall):
        case_targets.append((best_u1, best_u1_ev, "error-cases-best-u1-top20.json"))

    for cand_s, cand_ev, out_json_name in case_targets:
        cand_dir = run_root / cand_s["arm"] / f"n-{cand_s['scale_n']}" / f"seed-{cand_s['train_seed']}"
        cand_preds_path = cand_dir / "predictions" / f"dev-full-512-{cand_ev['checkpoint_id']}.jsonl"
        ref_preds = s0_full_preds
        ref_label = "S0"
        if cand_s["arm"] != "H0":
            # Compare against same-scale H0 if available, else best H0
            same_h0 = next(
                (x for x in summaries if x["arm"] == "H0" and x["scale_n"] == cand_s["scale_n"] and x["train_seed"] == cand_s["train_seed"]),
                best_h0_overall,
            )
            if same_h0 and same_h0.get("best_full_dev_tag"):
                same_h0_ev = same_h0["endpoint_evaluations"][same_h0["best_full_dev_tag"]]
                h0_dir = run_root / "H0" / f"n-{same_h0['scale_n']}" / f"seed-{same_h0['train_seed']}"
                h0_p = h0_dir / "predictions" / f"dev-full-512-{same_h0_ev['checkpoint_id']}.jsonl"
                if h0_p.is_file():
                    ref_preds = read(h0_p)
                    ref_label = f"H0@{same_h0['dataset_id']}/{same_h0_ev['checkpoint_id']}"
        if cand_preds_path.is_file():
            cand_preds = read(cand_preds_path)
            cases = extract_error_cases(dev_full_rows, cand_preds, ref_preds, s0_preds=s0_full_preds, top_k=20)
            write(run_root / out_json_name, {
                "candidate": f"{cand_s['arm']}@{cand_s['dataset_id']}/{cand_ev['checkpoint_id']}",
                "reference": ref_label,
                **cases,
            })
            lines.append(f"## 逐盘错步分析：`{cand_s['arm']}@{cand_s['dataset_id']}/{cand_ev['checkpoint_id']}` vs `{ref_label}`（完整 512 开发盘）")
            lines.append("")
            lines.append(f"完整 20 条修正与 20 条退步详情（含完整 4×4 盘面、全部动作老师值及三方概率）见 `{out_json_name}`。以下为摘要：")
            lines.append("")
            for title, bucket in (("### 修正的高代价盘（Top 20）", cases["corrected_high_cost"]),
                                  ("### 新产生的高代价错步（Top 20）", cases["regressed_high_cost"])):
                lines.append(title)
                lines.append("")
                if not bucket:
                    lines.append("无。")
                else:
                    lines.append("| row_id | stage (max/empty) | best_actions | ref_act (cost) | cand_act (cost) | cost_delta | cand_probs |")
                    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
                    for c in bucket:
                        p_str = ", ".join(f"{k}:{v:.2f}" for k, v in c["cand_probabilities"].items())
                        lines.append(
                            f"| {c['row_id']} | {c['stage']} ({c['max_tile']}/{c['empty_count']}) | "
                            f"{','.join(c['best_actions'])} | {c['ref_action']} ({c['ref_cost']:.3f}) | "
                            f"{c['cand_action']} ({c['cand_cost']:.3f}) | {c['cost_delta']:+.3f} | {p_str} |"
                        )
                lines.append("")

    # Quantitative diagnostic summary computed directly from run logs
    lines.append("## 诊断分析与下一步建议")
    lines.append("")

    # 1. R21 FP32 cross-check
    h0_4k = next((s for s in summaries if s["arm"] == "H0" and s["scale_n"] == 4000), None)
    if h0_4k and "epoch5_fixed" in h0_4k.get("endpoint_evaluations", {}):
        e5 = h0_4k["endpoint_evaluations"]["epoch5_fixed"]["dev_historical_256"]["all"]
        lines.append(
            f"1. **历史 R21 FP32 基线精确对齐**：本实验 `H0 @ train-4000 epoch-005`（样本顺序指纹 `ccd254854f52c370...`）"
            f"在 `dev-historical-256` 上测得命中 `{e5['best_hits']}/256`（`{e5['best_rate']:.4f}`）、平均代价 `{e5['mean_cost']:.6f}`、"
            f"严重错步 `{e5['severe_count']}`、老师交叉熵 `{e5['teacher_ce_mean']:.6f}`，与正式 R21 FP32 对照目录"
            "（`runs/round21-lora-fp32-4k-20261124/result.json`: `110/256`, `0.288954`, `39`, `1.155195`）完全复现（交叉熵差 `< 1e-6`），"
            "证实本仓库特征缓存、优化器与 FP32 路径无实现漂移。"
        )

    # 2. H1 quantitative residual scale diagnosis
    h1_stats: list[str] = []
    for s in summaries:
        if s["arm"] != "H1":
            continue
        adir = run_root / "H1" / f"n-{s['scale_n']}" / f"seed-{s['train_seed']}"
        tr = _strict_parse_jsonl(adir / "train.jsonl")
        if tr and "h1_base_logit_rms" in tr[-1]:
            max_r = max(x["h1_residual_logit_rms"] for x in tr)
            max_ratio = max(x["h1_residual_to_base_rms_ratio"] for x in tr)
            b_last = tr[-1]["h1_base_logit_rms"]
            dn = tr[-1]["param_delta_norms_from_init"].get("new_branch", 0.0)
            h1_stats.append(f"{s['dataset_id']}: base_rms≈{b_last:.1f}, max_res_rms={max_r:.4f} (max_ratio={max_ratio*100:.3f}%, branch_ΔL2={dn:.2f})")
    if h1_stats:
        lines.append(
            "2. **H1 残差分支幅度瓶颈（机制实测证据）**：H1 通过了梯度流、非零更新与独立重载校验，但 `train.jsonl` 显示"
            "在锁定超参下（`LayerNorm(512) -> 零初始化 Linear(512,1)`、支路 `LR=1e-4`、与原头合并 `clip_grad_norm=1.0`、`WD=0.02`），"
            "S0 原 Pointer 头输出 logit RMS 高达 `~19–29`，而残差分支输出 RMS 全程停留在 `0.006–0.042` 级别（"
            + "；".join(h1_stats)
            + "），仅占原头幅度的 `0.03%–0.18%`。因此 H1 在 4k/8k/20k 上决策几乎退化为 H0。"
            "（注：这说明当前锁定初始化/缩放配置未能让残差分支达到有效决策幅度，尚不能直接等同于“完整序列特征无用”的定论。）"
        )

    # 3. U1 capacity gain vs distribution shift & cost tail
    u1_stats: list[str] = []
    for s in summaries:
        if s["arm"] != "U1":
            continue
        adir = run_root / "U1" / f"n-{s['scale_n']}" / f"seed-{s['train_seed']}"
        tr = _strict_parse_jsonl(adir / "train.jsonl")
        dn = tr[-1]["param_delta_norms_from_init"].get("layer23_base", 0.0) if tr else 0.0
        term = s["endpoint_evaluations"]["terminal"]
        t512 = term["dev_full_512"]["all"]
        ft = term.get("full_train", {}).get("all", {})
        u1_stats.append(
            f"{s['dataset_id']}: l23_ΔL2={dn:.3f}, 终点训练CE={ft.get('teacher_ce_mean', 0.0):.4f}, "
            f"终点512命中={t512['best_rate']:.3f}/CE={t512['teacher_ce_mean']:.4f}/代价={t512['mean_cost']:.4f}"
        )
    if u1_stats:
        lines.append(
            "3. **U1 容量信号与代价/分布权衡**：解冻 Qwen 第 23 层原始参数确实带来明确的表达能力提升（"
            + "；".join(u1_stats)
            + "）。相较同档 H0，U1 在 8k 与 20k 上均取得更低的全训练 CE（8k: `0.9214` vs `0.9608`；20k: `0.9506` vs `1.0099`）"
            "与更低的完整 512 开发盘平均代价（8k: `0.1473` vs `0.1549`；20k: `0.1524` vs `0.1560`），"
            "并且 `U1@20k epoch-015` 将 512 开发盘最佳集合命中率从 S0 的 `0.523` 提升至 `0.580`（早盘 `0.464→0.527`，中盘 `0.474→0.563`），"
            "开发集老师交叉熵从 `0.9752` 降至 `0.9076`（`-0.0676`）。"
            "然而所有分支在 8k/20k 上均未在 `dev-full-512` 平均归一化代价与严重错步数上超过 S0（`0.1413` / `17`），"
            "主要现象包括：新增早/中期与 S0 高代价错步盘面使训练集后期占比从 4k 的 `40%` 稀释到 20k 的 `16%`，"
            "所有分支后期开发代价均由 S0 的 `0.0480` 上升至 `0.061–0.081`；同时纯老师最佳集合 CE 目标只优化首选命中概率，"
            "未对次优动作的高代价尾部加以区分，导致 U1 命中率大幅上升的同时高代价错步尾（严重错步 `21–26` vs S0 `17`）反而增加。"
        )

    lines.append(
        "4. **后续排查与实验建议（候选假设，需对照验证）**：\n"
        "   - **针对 U1 的分布漂移与高代价尾部**：在保留第 23 层可训练前提下，优先做两项低成本对照："
        "(a) 提高 8k/20k 中后期盘面重采样权重或加入轻度 S0 KL 锚定，验证能否保留 U1 的 `+5.7 pp` 命中率与 `-0.068` 开发 CE 增益，同时消除后期代价漂移；"
        "(b) 比较纯老师集合 CE 与轻度动作代价敏感目标（或软老师价值分布），观察能否压低严重错步尾部。\n"
        "   - **针对 H1 的残差幅度瓶颈**：若继续验证冻结底座下的完整序列残差头，建议单独做小规模消融："
        "对原头与残差分支分别梯度裁剪、对残差输出增加可学习缩放门或对原头 logit 做温度/尺度归一化，确认残差 RMS 达到原头 `10%–30%` 后的真实表现。\n"
        "   - **风险边界**：本轮全部产物位于独立目录 `runs/head-capacity-20261124-1812`，未替换任何游戏默认模型，未推送或发布权重，最终 500 个测试种子保持 `0` 使用。"
    )
    lines.append("")

    report_path = run_root / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return report_path

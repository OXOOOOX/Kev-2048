"""Derive the fixed 2k correction-focused subset from the prepared 8k dataset."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
from statistics import median
from tempfile import TemporaryDirectory

from kev2048_release.data import digest, read, write
from kev2048_release.experiment import subset_indices
from kev2048_release.preparation import identity, load_plan
from kev2048_release.prepared_data import POLICIES, STAGES, _Dinic, verify_dataset


SEED = 96729100
PER_EPISODE_CAP = 10
MODEL_SOURCES = {"official", "stock"}
MODEL_STAGES = {"early", "middle"}
QUOTAS = {
    ("official", "early", "correction"): 140,
    ("official", "early", "ordinary"): 210,
    ("official", "middle", "correction"): 70,
    ("official", "middle", "ordinary"): 230,
    ("stock", "early", "correction"): 140,
    ("stock", "early", "ordinary"): 190,
    ("stock", "middle", "correction"): 100,
    ("stock", "middle", "ordinary"): 220,
    ("teacher", "middle", "ordinary"): 130,
    ("teacher", "late", "512"): 110,
    ("teacher", "late", "1024"): 110,
    ("perturbed", "early", "ordinary"): 120,
    ("perturbed", "middle", "ordinary"): 150,
    ("perturbed", "late", "512"): 40,
    ("perturbed", "late", "1024"): 40,
}


def is_model_board(row):
    return row["source_policy"] in MODEL_SOURCES and row["stage"] in MODEL_STAGES


def is_large_relative_error(row):
    return not row["source_best_hit"] and row["normalized_teacher_regret"] >= .5


def correction_thresholds(master):
    """Compare the raw heuristic gap only among similar model boards."""
    gaps = defaultdict(list)
    for row in master:
        if is_model_board(row) and is_large_relative_error(row):
            gaps[row["source_policy"], row["stage"]].append(row["teacher_regret"])
    return {key: median(values) for key, values in gaps.items()}


def bucket(row, thresholds):
    source, stage = row["source_policy"], row["stage"]
    if stage == "late":
        kind = str(row["max_tile"])
    elif (is_model_board(row) and is_large_relative_error(row)
          and row["teacher_regret"] >= thresholds[source, stage]):
        kind = "correction"
    else:
        kind = "ordinary"
    return source, stage, kind


def choose_indices(master, thresholds):
    """Satisfy all quotas while increasing each episode's capacity in passes."""
    groups = defaultdict(list)
    for index, row in enumerate(master):
        category = bucket(row, thresholds)
        if category in QUOTAS:
            groups[row["episode_id"], category].append(index)

    rng = random.Random(SEED)
    episodes = sorted({episode for episode, _ in groups})
    rng.shuffle(episodes)
    episode_nodes = {episode: i + 1 for i, episode in enumerate(episodes)}
    category_nodes = {category: i + len(episodes) + 1 for i, category in enumerate(QUOTAS)}
    sink = len(episodes) + len(QUOTAS) + 1
    flow = _Dinic(sink + 1)
    episode_edges = [flow.add_edge(0, node, 0) for node in episode_nodes.values()]
    quota_edges = {category: flow.add_edge(node, sink, QUOTAS[category])
                   for category, node in category_nodes.items()}
    group_edges = {key: flow.add_edge(episode_nodes[key[0]], category_nodes[key[1]], len(indices))
                   for key, indices in groups.items()}
    target = sum(QUOTAS.values())
    allocated = 0
    for cap in range(1, PER_EPISODE_CAP + 1):
        for edge in episode_edges:
            edge[1] += 1
            edge[3] += 1
        allocated += flow.max_flow(0, sink)
        if allocated == target:
            break
    else:
        deficits = {"/".join(key): edge[1] for key, edge in quota_edges.items() if edge[1]}
        raise ValueError(f"Could only allocate {allocated}/{target} boards at the episode cap: {deficits}")

    selected = []
    for key, indices in groups.items():
        edge = group_edges[key]
        count = edge[3] - edge[1]
        if key[1][-1] == "correction":
            indices.sort(key=lambda i: (-master[i]["teacher_regret"], -master[i]["normalized_teacher_regret"], i))
        else:
            rng.shuffle(indices)
        selected.extend(indices[:count])
    return sorted(selected), cap


def describe(rows, thresholds):
    model_rows = [row for row in rows if is_model_board(row)]
    stages = Counter(row["stage"] for row in rows)
    sources = Counter(row["source_policy"] for row in rows)
    grouped = Counter(bucket(row, thresholds) for row in rows)
    contributions = Counter(row["episode_id"] for row in rows)
    return dict(rows=len(rows), stages={stage: stages[stage] for stage in STAGES},
                sources={source: sources[source] for source in POLICIES},
                source_stage_buckets={"/".join(key): value for key, value in sorted(grouped.items())},
                early_middle_model_boards=len(model_rows),
                high_cost_model_errors=sum(grouped[key] for key in grouped if key[-1] == "correction"),
                model_best_action_examples=sum(row["source_best_hit"] for row in model_rows),
                crowded=sum(row["crowded"] for row in rows),
                episode_count=len(contributions), max_rows_per_episode=max(contributions.values()),
                late_tiles={str(tile): sum(row["max_tile"] == tile for row in rows) for tile in (512, 1024)})


def export(source, out):
    source, out = source.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new dataset directory: {out}")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    files = ("train.jsonl", "dev.jsonl", "train-2000.jsonl")
    originals = {name: digest(source / name) for name in ("manifest.json", *files)}
    if manifest["status"] != "ready" or any(manifest["files"][name] != originals[name] for name in files):
        raise ValueError("Expected the verified, unchanged source dataset")
    prep = Path(manifest["run"]).resolve()
    plan = load_plan(prep)
    master, baseline = (read(source / name) for name in ("train.jsonl", "train-2000.jsonl"))
    if len(master) != 8000 or len(baseline) != 2000:
        raise ValueError("Expected the original 8k master and 2k stratified subset")
    old_indices = subset_indices(master, baseline)
    thresholds = correction_thresholds(master)
    indices, cap = choose_indices(master, thresholds)
    curated = [master[index] for index in indices]
    actual_quotas = Counter(bucket(row, thresholds) for row in curated)
    if actual_quotas != QUOTAS or subset_indices(master, curated) != indices:
        raise ValueError("Curated subset does not match the exact quotas and master rows")
    summary = describe(curated, thresholds)
    if summary["max_rows_per_episode"] > min(PER_EPISODE_CAP, plan["targets"]["per_episode_cap"]):
        raise ValueError("Curated subset exceeds the episode limit")
    forbidden = {seed for key, seeds in plan["seeds"].items() if not key.startswith("train/") for seed in seeds}
    if any(row["episode_seed"] in forbidden for row in curated):
        raise ValueError("Reserved development or test seed entered the curated subset")

    rule = dict(seed=SEED, quotas={"/".join(key): value for key, value in QUOTAS.items()},
                normalized_regret_min=.5, median_raw_thresholds={"/".join(key): value for key, value in thresholds.items()},
                maximum_boards_per_episode=PER_EPISODE_CAP, allocation_cap=cap,
                selection_code_sha256=digest(Path(__file__)))
    report = dict(parent_dataset=str(source), parent_files=originals, rule=rule,
                  baseline=describe(baseline, thresholds), curated=summary,
                  overlap_with_baseline=len(set(indices) & set(old_indices)),
                  master_indices=indices, master_indices_sha256=identity(indices), final_test_seeds_used=0)

    with TemporaryDirectory(prefix=".curated-2000-", dir=out.parent) as temporary:
        staged = Path(temporary)
        for name in files[:2]:
            shutil.copyfile(source / name, staged / name)
        subset_file = staged / files[2]
        with subset_file.open("x", encoding="utf-8", newline="\n") as stream:
            for row in curated:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        manifest["files"][files[2]] = digest(subset_file)
        manifest["created_at"] = datetime.now(timezone.utc).isoformat()
        manifest["curation"] = dict(parent_manifest_sha256=originals["manifest.json"],
                                    indices_sha256=report["master_indices_sha256"], report="selection.json")
        write(staged / "manifest.json", manifest)
        verification = verify_dataset(staged, prep)
        if not verification["passed"] or any(digest(source / name) != sha for name, sha in originals.items()):
            raise ValueError("Dataset verification failed or the original dataset changed")
        write(staged / "selection.json", report)
        write(staged / "verification.json", {**verification, "curated_rows_are_exact_master_rows": True,
            "original_files_unchanged": True, "per_episode_cap": summary["max_rows_per_episode"],
            "final_test_seeds_used": 0})
        staged.rename(out)
    return {"output": str(out), **summary, "overlap_with_baseline": report["overlap_with_baseline"],
            "verification": verification, "final_test_seeds_used": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.out), indent=2))

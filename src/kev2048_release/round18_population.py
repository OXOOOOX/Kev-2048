"""Audit all max-64 training boards before defining a learnability fit."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .data import digest, read
from .game import d4, flatten
from .improve import lock_json
from .preparation import RunLock, identity, load_plan
from .prepared_data import _atomic_jsonl
from .round17_diagnosis import _choice, _object, _pin, _snapshot, _teacher_labels


SEEDS = (96730100, 96731100)
EPOCHS = tuple(range(41, 51))
GROUPS = ("hard", "easy", "other")


def classify(trajectories):
    """Classify jointly across both seeds, with inclusive eight-of-ten bounds."""
    if tuple(trajectories) != tuple(map(str, SEEDS)) or any(len(rows) != len(EPOCHS) for rows in trajectories.values()):
        raise ValueError("Population classification requires both complete ten-epoch trajectories")
    counts = {seed: dict(hits=sum(row["hit"] for row in decisions), strict=sum(row["strict"] for row in decisions))
              for seed, decisions in trajectories.items()}
    if all(count["strict"] >= 8 for count in counts.values()):
        return "hard", counts
    if all(count["hits"] >= 8 and count["strict"] == 0 for count in counts.values()):
        return "easy", counts
    return "other", counts


def _row_hash(rows):
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_refs(source, replay, files):
    refs = {}
    continued = source / "continuation"
    for seed in SEEDS:
        name = f"seed-{seed}"
        trial = continued / name
        report = _object(files, trial / "result.json", replay["files"][f"{name}/result.json"])
        if (report != replay["trials"][str(seed)] or report["continuation_identity"] != replay["identity"]
                or report["completed_epochs"] != 50 or report["training_seed"] != seed or report["final_test_seeds_used"]):
            raise ValueError("Round 18 requires both sealed continuation trajectories")
        all_refs = _object(files, trial / "epoch-checkpoints.json", report["artifacts"]["epoch-checkpoints.json"])
        screens_path = _pin(files, trial / "screen-history.json", report["artifacts"]["screen-history.json"])
        screens = {row["epoch"]: row for row in read_json_array(screens_path)}
        for file, sha in report["checkpoint_files"].items():
            _pin(files, trial / "checkpoint" / file, sha)
        for epoch in EPOCHS:
            ref = all_refs[str(epoch)]
            path = Path(ref["path"]).resolve()
            if not path.is_relative_to(trial / "states") or ref["identity"] != report["identity"]:
                raise ValueError("An epoch reference differs from its continuation trial")
            _pin(files, path, report["artifacts"][path.relative_to(trial).as_posix()])
            _pin(files, path, ref["sha256"])
            refs[seed, epoch] = dict(ref, head_sha256=screens[epoch]["head_state_sha256"])
    return refs


def read_json_array(path):
    value = json.loads(Path(path).read_bytes())
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array: {path}")
    return value


def _inputs(out):
    files = {}
    plan = _object(files, out / "plan.json")
    protected = _snapshot(out / "source-snapshot.json", files)
    source = Path(plan["source_run"]).resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("Population output overlaps the source archive")
    proof = _object(files, source / "verification.json")
    result = _object(files, source / "result.json", proof["result_sha256"])
    replay = _object(files, source / "continuation/result.json", result["files"]["continuation/result.json"])
    if (result["status"] != "completed" or result["identity"] != plan["source_identity"]
            or replay["identity"] != result["continuation_identity"] or replay["status"] != "completed"
            or plan["seeds"] != list(SEEDS) or plan["source_epochs"] != list(EPOCHS)
            or any(record["final_test_seeds_used"] for record in (plan, result, replay))
            or plan["development_boards_used_for_training"] or plan["training_rows"] != 4000):
        raise ValueError("Population plan or completed continuation source differs")
    continued = _object(files, source / "continuation/resolved-config.json", replay["files"]["resolved-config.json"])
    r16 = Path(_object(files, source / "plan.json")["source_run"])
    r15 = Path(_object(files, r16 / "plan.json")["source_run"])
    setup = _object(files, r15 / "resolved-config.json")
    sources = {k: Path(setup["sources"][k]).resolve() for k in ("teacher", "onpolicy", "restored")}
    for value in sources.values():
        if value.is_relative_to(out) or out.is_relative_to(value):
            raise ValueError("Population output overlaps a frozen training source")
    teacher, onpolicy, restored = (sources[k] for k in ("teacher", "onpolicy", "restored"))
    official = Path(continued["config"]["checkpoint"])
    _pin(files, official / "head.pt", continued["official_frozen_files"]["checkpoint/head.pt"])
    train_paths = [_pin(files, root / "data/train.jsonl") for root in (teacher, onpolicy, restored)]
    train = read(train_paths[-1])
    raw = [path.read_bytes().splitlines(keepends=True) for path in train_paths]
    restore_manifest = _object(files, restored / "data/manifest.json")
    restored_indices = set(restore_manifest["restored_indices"])
    if (not all(len(records) == len(train) == 4000 for records in raw) or len(restored_indices) != 203
            or not restored_indices.issubset(range(len(train))) or _row_hash(train) != continued["train_rows_sha256"]
            or any(line != raw[0 if i in restored_indices else 1][i] for i, line in enumerate(raw[2]))):
        raise ValueError("Round 14 training rows do not match the bound frozen feature rows")
    indexed = [(i, row) for i, row in enumerate(train) if row["max_tile"] == 64]
    if len(indexed) != 502 or len({d4(flatten(row["board"])) for _, row in indexed}) != len(indexed):
        raise ValueError("Expected the exact D4-unique max64 population in original row order")
    prep = Path(continued["config"]["preparation"])
    prep_plan = load_plan(prep)
    final = prep_plan["seeds"]["final_test"]
    if (len(set(final)) != plan["final_test_pool_size"] or identity(final) != plan["final_test_seed_list_sha256"]
            or any(row["split"] != "train" or row["episode_seed"] in final for row in train)):
        raise ValueError("Training-only population or final holdout does not match the locked plan")
    teacher_dir = Path(prep_plan["teacher_dir"])
    dll = _object(files, teacher_dir / "manifest.json", prep_plan["teacher_manifest_sha256"])
    _pin(files, teacher_dir / "teacher.dll", dll["dll_sha256"])
    for path in (prep / "plan.json", prep / "plan-lock.json", Path(__file__)):
        _pin(files, path)
    for module in ("round17_diagnosis.py", "teacher.py", "game.py", "round10_fit.py", "round12_fit.py",
                   "round15_review.py", "improve_fit.py", "feature_cache.py", "native.py"):
        _pin(files, Path(__file__).with_name(module))
    for root in (teacher, onpolicy):
        manifest = _object(files, root / "features/manifest.json")
        for shard in manifest["splits"]["train"]["shards"]:
            _pin(files, shard["path"], shard["file_sha256"])
    refs = _source_refs(source, replay, files)
    binding = dict(inputs_sha256=files, protected_files=protected, source_identity=result["identity"],
                   continuation_identity=replay["identity"], original_train_sha256=digest(train_paths[-1]),
                   original_train_rows_sha256=continued["train_rows_sha256"], final_test_seed_list_sha256=identity(final),
                   original_train_indices=[i for i, _ in indexed], device="cuda")
    binding["identity"] = identity(binding)
    return indexed, sources, restored_indices, continued["config"], teacher_dir, refs, binding


def _predictions(target, indexed, sources, restored, config, refs, run_id):
    rows = [row for _, row in indexed]
    evidence = {}
    missing = []
    for (seed, epoch), ref in refs.items():
        name = f"predictions-{seed}-{epoch}.json"
        path = target / name
        assigned = dict(run_identity=run_id, seed=seed, epoch=epoch, source=ref)
        if path.exists():
            value = json.loads(path.read_bytes())
            if (value["identity"] != identity({k: v for k, v in value.items() if k != "identity"})
                    or value["binding"] != assigned or len(value["predictions"]) != len(rows)):
                raise ValueError(f"Existing population prediction differs: {path}")
            evidence[seed, epoch] = value["predictions"]
        else:
            missing.append((seed, epoch, path, assigned))
    if not missing:
        return evidence
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from kev.checkpoint import read_meta
    from kev.model import PointerHead
    from . import improve_fit, native, round10_fit, round15_review

    native.configure(SimpleNamespace(device="cuda", threads=2))
    pools = {k: round15_review.archived(sources[k], "train", "cpu") for k in ("teacher", "onpolicy")}
    features = []
    for index, row in indexed:
        original, tensors = pools["teacher" if index in restored else "onpolicy"]
        if original[index] != row:
            raise ValueError("Archived feature index does not match its original training board")
        q, k = tensors[index]
        features.append((q.to("cuda"), k.to("cuda")))
    del pools
    meta = read_meta(config["checkpoint"])
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to("cuda")
    for seed, epoch, path, assigned in missing:
        ref = refs[seed, epoch]
        payload = torch.load(ref["path"], map_location="cpu", weights_only=True)
        state = payload["state"]
        if (payload["identity"] != ref["identity"] or state["history"][-1]["epoch"] != epoch
                or state["config"]["seed"] != seed or round10_fit._state_hash(state["head_state"]) != ref["head_sha256"]):
            raise ValueError("A source epoch does not contain the bound actual head weights")
        head.load_state_dict(state["head_state"])
        predictions = improve_fit.predict(head, rows, features)
        value = dict(binding=assigned, predictions=predictions)
        value["identity"] = identity(value)
        lock_json(path, value)
        evidence[seed, epoch] = predictions
    return evidence


def _inventory(indexed, predictions, audits, sources, restored):
    result = []
    for offset, (index, row) in enumerate(indexed):
        series = {str(seed): [_choice(row, predictions[seed, epoch][offset], epoch) for epoch in EPOCHS]
                  for seed in SEEDS}
        group, counts = classify(series)
        labels = {key: audits[offset][key] for key in ("depth3", "depth5", "stable_best_set", "disjoint_best_sets")}
        record = {key: row[key] for key in ("board", "max_tile", "empty_count", "valid_moves", "best_actions", "action",
                                           "action_values", "episode_seed", "episode_id", "ply", "source_policy", "d4_canonical")}
        feature_source = sources["teacher" if index in restored else "onpolicy"]
        result.append(dict(index=index, original_train_index=index, feature_source_run=str(feature_source), **record,
                           group=group, teacher_audit=labels, per_seed_counts=counts, trajectories=series))
    return result


def _distribution(rows):
    return dict(rows=len(rows), episodes=len({r["episode_seed"] for r in rows}),
                by_episode=dict(sorted(Counter(str(r["episode_seed"]) for r in rows).items())),
                by_source=dict(Counter(r["source_policy"] for r in rows)),
                empty_cells=dict(sorted(Counter(str(r["empty_count"]) for r in rows).items())),
                legal_action_counts=dict(sorted(Counter(str(len(r["valid_moves"])) for r in rows).items())),
                best_primary_direction=dict(Counter(r["action"] for r in rows)),
                best_direction_membership=dict(Counter(move for r in rows for move in r["best_actions"])),
                best_direction_sets=dict(Counter(",".join(sorted(r["best_actions"])) for r in rows)))


def episode_capacity(hard, easy):
    """Count balanced capacities under whole-episode partitioning without choosing rows."""
    counts = defaultdict(lambda: [0, 0])
    for group, rows in enumerate((hard, easy)):
        for row in rows:
            counts[row["episode_seed"]][group] += 1
    reachable = [1] + [0] * len(hard)
    for h, e in counts.values():
        for size in range(len(hard), h - 1, -1):
            reachable[size] |= reachable[size - h] << e
    pairs = [(h, e) for h, mask in enumerate(reachable) for e in range(len(easy) + 1) if mask >> e & 1]
    return dict(episodes=len(counts), shared_group_episodes=sum(h > 0 and e > 0 for h, e in counts.values()),
                max_equal_hard_easy_per_side=max(min(h, e, len(hard) - h, len(easy) - e) for h, e in pairs),
                max_balanced_fit_per_group_by_minimum_validation_per_group={
                    str(n): max((min(len(hard) - h, len(easy) - e) for h, e in pairs if h >= n and e >= n), default=None)
                    for n in (0, 4, 8, 16, 24, 32)},
                distinct_episode_partitions_by_row_count=len(pairs))


def _completed(output, target, binding):
    if not output.exists():
        return None
    report = json.loads(output.read_bytes())
    if (report["status"] != "completed" or report["binding"] != binding
            or report["identity"] != identity({k: v for k, v in report.items() if k != "identity"})):
        raise ValueError("Completed population does not match its bound inputs")
    for name, sha in report["files"].items():
        _pin({}, target / name, sha)
    return report


def run(out):
    out = Path(out).resolve()
    indexed, sources, restored, config, teacher_dir, refs, binding = _inputs(out)
    target = out / "population"
    target.mkdir(exist_ok=True)
    output = target / "result.json"
    with RunLock(target):
        if previous := _completed(output, target, binding):
            return previous
        predictions = _predictions(target, indexed, sources, restored, config, refs, binding["identity"])
        audited = _teacher_labels(target, [row for _, row in indexed], teacher_dir, binding["identity"])
        labels = audited["rows"]
        if (audited["depth3_exact_rows"] != len(indexed) or len(labels) != len(indexed)
                or [r["index"] for r in labels] != list(range(len(indexed)))):
            raise ValueError("Teacher audit does not cover the complete max64 training population")
        rows = _inventory(indexed, predictions, labels, sources, restored)
        selected = {group: [row for row in rows if row["group"] == group] for group in GROUPS}
        stable = {group: [row for row in group_rows if row["teacher_audit"]["stable_best_set"]]
                  for group, group_rows in selected.items()}
        table = target / "rows.jsonl"
        if table.exists():
            if read(table) != rows:
                raise ValueError("Previously written population rows differ")
        else:
            _atomic_jsonl(table, rows)
        names = ["rows.jsonl", "teacher-labels.json", *(f"predictions-{seed}-{epoch}.json" for seed, epoch in refs)]
        report = dict(status="completed", binding=binding, population_rows=len(rows), epochs=list(EPOCHS),
                      source_epochs_verified=len(refs), depth3_exact_rows=audited["depth3_exact_rows"],
                      distributions={name: dict(all=_distribution(selected[name]), stable=_distribution(stable[name]))
                                     for name in GROUPS},
                      total=dict(all=_distribution(rows), stable=_distribution([r for rs in stable.values() for r in rs])),
                      stable_hard_easy_episode_capacity=episode_capacity(stable["hard"], stable["easy"]),
                      selection="inventory and episode capacities only", new_encoder_rows=0, new_optimizer_steps=0,
                      development_boards_used_for_training=0, final_test_seeds_used=0,
                      files={name: digest(target / name) for name in names})
        report["identity"] = identity(report)
        lock_json(output, report)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.out)
    print(json.dumps(dict(identity=report["identity"], rows=report["population_rows"],
                          groups={k: {kind: v[kind]["rows"] for kind in ("all", "stable")}
                                  for k, v in report["distributions"].items()},
                          episode_capacity=report["stable_hard_easy_episode_capacity"],
                          final_test_seeds_used=report["final_test_seeds_used"])), flush=True)

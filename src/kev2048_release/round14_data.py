"""Restore 203 teacher-trajectory boards at their original max-128 positions."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from .data import digest
from .game import d4, flatten
from .improve import lock_json
from .preparation import RunLock, identity
from .round12_data import POLICY, _buckets, _high
from .staged_gameplay import read_object


RESTORE_COUNTS = {False: 101, True: 102}
TILE = 128


def _verified_source(root, arm):
    result = read_object(root / "result.json")
    proof = read_object(root / "verification.json")
    result_sha = digest(root / "result.json")
    expected_result_sha = (proof["primary_result_sha256"] if arm == "teacher-4000-kl0"
                           else proof["evidence_sha256"]["result.json"])
    if (result_sha != expected_result_sha or result["status"] != "completed"
            or result["arm"] != arm or result["final_test_seeds_used"] != 0):
        raise ValueError(f"Round 14 requires the verified {arm} archive")
    names = ["data/manifest.json", "data/train.jsonl"]
    if arm == "onpolicy-4000-kl0":
        names.extend(("plan.json", "data/new-boards.jsonl"))
    files = {"result.json": result_sha, "verification.json": digest(root / "verification.json")}
    for name in names:
        files[name] = digest(root / name)
        if files[name] != result["artifacts"][name]:
            raise ValueError(f"The source artifact changed: {root / name}")
    return files


def _read_rows(path, count):
    lines = path.read_bytes().splitlines(keepends=True)
    if len(lines) != count or any(not line.endswith(b"\n") for line in lines):
        raise ValueError(f"Expected {count} complete single-line training rows in {path}")
    return [json.loads(line) for line in lines], lines


def _restored_indices(teacher, current, additions, mapping):
    mapped = {entry["index"]: entry["new_index"] for entry in mapping}
    if (len(mapping) != 1000 or len(mapped) != 1000 or not set(mapped).issubset(range(4000))
            or set(mapped.values()) != set(range(1000))):
        raise ValueError("Round 12 must provide a one-to-one map of the 1000 replacements")
    eligible = {False: [], True: []}
    for index, (teacher_row, current_row) in enumerate(zip(teacher, current, strict=True)):
        if index not in mapped:
            if teacher_row != current_row:
                raise ValueError(f"Retained board differs from the teacher archive at index {index}")
            continue
        if (current_row != additions[mapped[index]] or teacher_row["stage"] != current_row["stage"]
                or current_row["source_policy"] != POLICY):
            raise ValueError(f"Round 12 replacement differs from its source map at index {index}")
        if teacher_row["max_tile"] == current_row["max_tile"] == TILE and not _high(current_row):
            crowded = flatten(current_row["board"]).count(0) <= 2
            eligible[crowded].append(index)
    if {crowded: len(indices) for crowded, indices in eligible.items()} != {False: 102, True: 104}:
        raise ValueError("Expected exactly 206 same-index ordinary max-128 replacements")
    restored = []
    for crowded, count in RESTORE_COUNTS.items():
        ranked = sorted(eligible[crowded], key=lambda index: identity(["round14-max128", index]))
        restored.extend(ranked[:count])
    return sorted(restored)


def _stats(rows):
    max128 = [row for row in rows if row["max_tile"] == TILE]
    onpolicy = [row for row in rows if row["source_policy"] == POLICY]
    return dict(stage_counts=dict(Counter(row["stage"] for row in rows)),
                source_counts=dict(Counter(row["source_policy"] for row in rows)),
                selfplay_buckets=_buckets(onpolicy), max128_sources=dict(Counter(row["source_policy"] for row in max128)),
                max128_crowded=sum(flatten(row["board"]).count(0) <= 2 for row in max128))


def prepare(out, teacher_run, onpolicy_run):
    """Publish the new rows once and verify the byte-exact result on restart."""
    out, teacher_run, onpolicy_run = (Path(path).resolve() for path in (out, teacher_run, onpolicy_run))
    if any(out.is_relative_to(source) or source.is_relative_to(out) for source in (teacher_run, onpolicy_run)):
        raise ValueError("Round 14 data output must be separate from the source archives")
    target = out / "data"
    target.mkdir(parents=True, exist_ok=True)
    with RunLock(target):
        return _prepare(target, teacher_run, onpolicy_run)


def _prepare(target, teacher_run, onpolicy_run):
    teacher_files = _verified_source(teacher_run, "teacher-4000-kl0")
    onpolicy_files = _verified_source(onpolicy_run, "onpolicy-4000-kl0")
    teacher_source = read_object(teacher_run / "data/manifest.json")
    source = read_object(onpolicy_run / "data/manifest.json")
    source_plan = read_object(onpolicy_run / "plan.json")
    if (Path(source_plan["baseline_run"]).resolve() != teacher_run
            or source["final_test_seeds_used"] != 0
            or teacher_source["files"]["train.jsonl"] != teacher_files["data/train.jsonl"]
            or any(source["files"][name] != onpolicy_files["data/" + name]
                   for name in ("train.jsonl", "new-boards.jsonl"))):
        raise ValueError("Round 12 data is not sealed against this teacher archive")
    teacher, teacher_lines = _read_rows(teacher_run / "data/train.jsonl", 4000)
    current, current_lines = _read_rows(onpolicy_run / "data/train.jsonl", 4000)
    additions, _ = _read_rows(onpolicy_run / "data/new-boards.jsonl", 1000)
    restored = _restored_indices(teacher, current, additions, source["replacement_map"])
    restored_set = set(restored)
    rows = [teacher[i] if i in restored_set else row for i, row in enumerate(current)]
    train_bytes = b"".join(teacher_lines[i] if i in restored_set else line for i, line in enumerate(current_lines))
    before, after = _stats(current), _stats(rows)
    unchanged = all((left["stage"], left["max_tile"]) == (right["stage"], right["max_tile"])
                    for left, right in zip(current, rows, strict=True))
    if (not unchanged or len({d4(flatten(row["board"])) for row in rows}) != 4000
            or len(restored) != 203 or after["source_counts"] != {"teacher": 3203, POLICY: 797}
            or after["max128_sources"] != {"teacher": 203, POLICY: 212}
            or before["selfplay_buckets"] != source["selected_buckets"]
            or after["selfplay_buckets"] != {"early/high": 250, "early/ordinary": 250,
                                             "middle/high": 250, "middle/ordinary": 47}):
        raise ValueError("Restored data violates the fixed board counts, order or retained correction quotas")
    train_path = target / "train.jsonl"
    manifest_path = target / "manifest.json"
    train_sha = hashlib.sha256(train_bytes).hexdigest()
    if train_path.exists():
        if digest(train_path) != train_sha:
            raise ValueError("Previously written Round 14 train data differs from the restored rows")
    elif manifest_path.exists():
        raise ValueError("Completed Round 14 data is missing train.jsonl")
    else:
        temporary = train_path.with_suffix(".jsonl.tmp")
        temporary.write_bytes(train_bytes)
        temporary.replace(train_path)

    manifest = dict(schema_version=1, status="completed", rows=len(rows), restored_rows=len(restored),
                    restored_indices=restored, retained_onpolicy_indices=[i for i in range(4000) if i not in restored_set],
                    byte_exact_by_source=True, exact_stage_and_max_tile_order=True, selection_tile=TILE,
                    eligible_ordinary_same_tile_rows=206, restored_by_selfplay_crowding={"at_most_two": 102, "more_than_two": 101},
                    selection_method="SHA-256 of the Round 14 salt and zero-based original row index within crowding strata",
                    selection_uses_evaluation=False, before=before, after=after,
                    source_runs={str(teacher_run): teacher_files, str(onpolicy_run): onpolicy_files},
                    implementation_sha256=digest(Path(__file__)), final_test_seeds_used=0,
                    final_test_seed_list_sha256=source["final_test_seed_list_sha256"],
                    train_file=str(train_path), files={"train.jsonl": train_sha})
    manifest["identity"] = identity(manifest)
    lock_json(manifest_path, manifest)
    return manifest

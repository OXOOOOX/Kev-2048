"""Prepare pinned FP32 features for the move-list order control."""

from collections import defaultdict
from copy import deepcopy
import gc
import inspect
import json
from pathlib import Path
import random

from . import experiment, feature_cache
from .assets import ORIGINAL_DIGESTS
from .data import digest, read, write
from .preparation import identity


STAGES = ("early", "middle", "late")
SEED = 96729100
PROBES_PER_STAGE = 64
CHUNK_ROWS = 32
VERSION = 1


def _ordered_rows(rows, order):
    result = []
    for row in rows:
        old = row["valid_moves"]
        moves = old[::-1] if order == "reverse" else old[1:] + old[:1]
        if len(moves) != len(set(moves)) or not moves:
            raise ValueError("Invalid legal move list")
        best = set(row["best_actions"])
        values = row["action_values"]
        if set(moves) != set(values) or not best or not best <= set(moves) or row["action"] not in best:
            raise ValueError("Invalid move labels for order control")
        changed = deepcopy(row)
        changed["valid_moves"] = moves
        changed["best_actions"] = [move for move in moves if move in best]
        changed["action_values"] = {move: values[move] for move in moves}
        if "probabilities" in row:
            probabilities = row["probabilities"]
            if isinstance(probabilities, dict) and probabilities.keys() == values.keys():
                changed["probabilities"] = {move: probabilities[move] for move in moves}
            elif isinstance(probabilities, (list, tuple)) and len(probabilities) == len(moves):
                changed["probabilities"] = [probabilities[old.index(move)] for move in moves]
            else:
                raise ValueError("Probabilities cannot be aligned with the legal move list")
        result.append(changed)
    return result


def reverse_rows(rows):
    """Return reversed questions with teacher targets still keyed by move name."""
    return _ordered_rows(rows, "reverse")


def half_groups(train):
    """Split the fixed 2k training set into stage-balanced groups of 1k."""
    if len(train) != 2000:
        raise ValueError("Order control requires exactly 2,000 training rows")
    groups = [1] * len(train)
    remaining_odd = sum(sum(row["stage"] == stage for row in train) % 2 for stage in STAGES) // 2
    rng = random.Random(SEED)
    for stage in STAGES:
        indices = [i for i, row in enumerate(train) if row["stage"] == stage]
        rng.shuffle(indices)
        count, odd = divmod(len(indices), 2)
        if odd and remaining_odd:
            count += 1
            remaining_odd -= 1
        for index in indices[:count]:
            groups[index] = 0
    if groups.count(0) != 1000 or any(row["stage"] not in STAGES for row in train):
        raise ValueError("Invalid training stages for the order control")
    return groups


def _probe_plan(dev):
    rng = random.Random(SEED)
    chosen, coverage = {}, {}
    for stage in STAGES:
        episodes = defaultdict(list)
        for index, row in enumerate(dev):
            if row["stage"] == stage and len(row["valid_moves"]) == len(set(row["valid_moves"])) == 4:
                episodes[row["episode_id"]].append(index)
        keys = sorted(episodes)
        eligible = sorted(i for group in episodes.values() for i in group)
        if len(eligible) < PROBES_PER_STAGE:
            raise ValueError(f"Insufficient four-move development boards: {stage}")
        rng.shuffle(keys)
        unique = {rng.choice(episodes[key]): "one_per_episode" for key in keys[:PROBES_PER_STAGE]}
        needed = PROBES_PER_STAGE - len(unique)
        extra = rng.sample([i for i in eligible if i not in unique], needed)
        chosen.update(unique)
        chosen.update({i: "stage_quota_fill" for i in extra})
        coverage[stage] = dict(eligible_rows=len(eligible), eligible_episodes=len(episodes),
                               distinct_episodes=len(unique), stage_quota_fill=needed)
    selected = sorted(chosen)
    return dict(schema_version=VERSION, seed=SEED, stage_quota=PROBES_PER_STAGE,
                dev_rows_sha256=identity(dev), indices=selected, coverage=coverage,
                selection=[dict(index=i, stage=dev[i]["stage"], episode_id=dev[i]["episode_id"],
                                ply=dev[i]["ply"], reason=chosen[i]) for i in selected])


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lock_json(path, value):
    if path.is_file():
        if _read_json(path) != value:
            raise ValueError(f"Previously frozen order-control evidence changed: {path}")
    else:
        write(path, value)


def _source(config, master, train, dev):
    root = Path(config["cache_run"]).resolve()
    paths = {name: root / name for name in ("feature-cache.json", "result.json", "resolved-config.json")}
    shas = {name: digest(path) for name, path in paths.items()}
    descriptor, result, resolved = (_read_json(path) for path in paths.values())
    if (result.get("status") != "completed" or result.get("feature_cache") != descriptor
            or result.get("identity") != resolved.get("identity")
            or resolved.get("identity") != identity({k: v for k, v in resolved.items() if k != "identity"})
            or (len(master), len(train), len(dev)) != (8000, 2000, 2000)
            or result.get("encoder_train_cache_rows") != len(master)):
        raise ValueError("Order control requires the sealed original 8k feature cache")
    data = Path(config["data"])
    files = {name: digest(data / name) for name in ("train.jsonl", "train-2000.jsonl", "dev.jsonl")}
    if files != {name: resolved["data_files"][name] for name in files}:
        raise ValueError("Original prepared training and development files changed")
    # The legacy key binds the master and development records. Check the separately
    # locked subset as well, including order, so A and B see the same original boards.
    if train != read(data / "train-2000.jsonl"):
        raise ValueError("Expected the original, ordered 2k training subset")
    source = dict(directory=str(root), descriptor_files=shas, data_files=files,
                  legacy_master_key=descriptor["train"]["master_key"])
    return descriptor, resolved, source


def _inputs(config, master, train, dev, source, pins):
    indices = experiment.subset_indices(master, train)
    plan = _probe_plan(dev)
    probes = [dev[i] for i in plan["indices"]]
    new_rows = dict(reverse_train=reverse_rows(train), reverse_probe=reverse_rows(probes),
                    cycle_probe=_ordered_rows(probes, "cycle"))
    groups = half_groups(train)
    frozen = dict(schema_version=VERSION, source=source, official_encoder=pins,
                  master_indices_sha256=identity(indices), master_rows_sha256=identity(master),
                  train_rows_sha256=identity(train), dev_rows_sha256=identity(dev),
                  probe_plan_sha256=identity(plan), half_groups_sha256=identity(groups),
                  shape={name: len(rows) for name, rows in new_rows.items()},
                  rows_sha256={name: identity(rows) for name, rows in new_rows.items()},
                  encoding="official_probs_head_inputs", dtype="fp32", device=config["device"],
                  threads=config["threads"])
    return indices, plan, new_rows, groups, frozen


def _original_chunks(descriptor, config, master, dev, master_key):
    root = Path(config["feature_cache"]).resolve() / master_key
    result = {}
    for name, rows in (("train", master), ("dev", dev)):
        info = descriptor[name]
        if info["master_key"] != master_key or info["split"] != name or info["rows"] != len(rows):
            raise ValueError(f"Legacy cache split identity changed: {name}")
        chunks = info["chunks"]
        offsets = list(range(0, len(rows), 512))
        if len(chunks) != len(offsets):
            raise ValueError(f"Legacy cache split has incomplete coverage: {name}")
        for offset, chunk in zip(offsets, chunks, strict=True):
            count = min(512, len(rows) - offset)
            path = root / f"{name}-{offset:05d}.features"
            key = identity(dict(master=master_key, split=name, offset=offset, count=count, format=1))
            if (chunk["offset"] != offset or chunk["rows"] != count or chunk["key"] != key
                    or Path(chunk["path"]).resolve() != path):
                raise ValueError(f"Legacy cache shard identity changed: {path}")
        result[name] = chunks
    return result


def _new_chunks(out, view, rows, frozen_key):
    for offset in range(0, len(rows), CHUNK_ROWS):
        batch = rows[offset:offset + CHUNK_ROWS]
        key = identity(dict(inputs=frozen_key, order=view, offset=offset, rows_sha256=identity(batch)))
        path = out / "cache" / f"{view}-{offset:05d}.features"
        yield batch, dict(offset=offset, rows=len(batch), key=key, path=str(path))


def _check_file(info, deadline):
    experiment.check_budget(deadline)
    path = Path(info["path"])
    if not path.is_file() or digest(path) != info["file_sha256"]:
        raise ValueError(f"Order-control feature shard missing or changed: {path}")


def _load_features(info, rows, width, device):
    path = Path(info["path"])
    values, error = feature_cache.read_features(path, info["key"], [len(r["valid_moves"]) for r in rows], width, device)
    if values is None:
        raise ValueError(f"Cannot read order-control feature shard {path}: {error}")
    return values


def _legacy_features(chunks, master, dev, indices, width, device, events, deadline):
    sides = {}
    for name, rows, requested in (("train", master, indices), ("dev", dev, list(range(len(dev))))):
        wanted = defaultdict(list)
        for i in requested:
            wanted[i // 512 * 512].append(i)
        by_index = {}
        for chunk in chunks[name]:
            _check_file(chunk, deadline)
            offset = chunk["offset"]
            if offset in wanted:
                values = _load_features(chunk, rows[offset:offset + chunk["rows"]], width, device)
                by_index.update((i, values[i - offset]) for i in wanted[offset])
        sides[name] = [by_index[i] for i in requested]
        events.emit("feature_cache_reused", split=f"order_normal_{name}", rows=len(requested),
                    shards=len(chunks[name]))
    return sides["train"], sides["dev"]


def _fresh_features(out, view, rows, frozen_key, tok, model, device, events, deadline, approved):
    import torch

    width = model.lm.config.hidden_size
    all_features, shards = [], []
    for batch, info in _new_chunks(out, view, rows, frozen_key):
        experiment.check_budget(deadline)
        path = Path(info["path"])
        if approved is not None:
            info["file_sha256"] = approved[len(shards)]["file_sha256"]
            _check_file(info, deadline)
            values = _load_features(info, batch, width, device)
        else:
            counts = [len(row["valid_moves"]) for row in batch]
            values, error = feature_cache.read_features(path, info["key"], counts, width, device)
            if values is None:
                if error != "missing":
                    events.emit("order_view_shard_rebuild", split=view, offset=info["offset"], reason=error)
                native = []
                for offset in range(0, len(batch), 8):
                    experiment.check_budget(deadline)
                    native.extend(experiment.official_features(tok, model, batch[offset:offset + 8]))
                feature_cache.write_features(path, info["key"], native, counts, width)
                values = _load_features(info, batch, width, device)
                if any(not torch.equal(q, rq) or not torch.equal(k, rk)
                       for (q, k), (rq, rk) in zip(native, values, strict=True)):
                    raise ValueError(f"Order-control feature shard changed on round trip: {path}")
            info["file_sha256"] = digest(path)
        all_features.extend(values)
        shards.append(info)
        if len(all_features) % 128 == 0 or len(all_features) == len(rows):
            events.emit("order_view_encoding", split=view, step=len(all_features), total=len(rows))
    return all_features, shards


def _audit_indices(train, dev, probe_indices):
    train_check = experiment.stratified_indices(train, 16)
    probe_set = set(probe_indices)
    dev_check = [i for i in experiment.stratified_indices(dev) if i not in probe_set][:6]
    probes = [dev[i] for i in probe_indices]
    probe_check = experiment.stratified_indices(probes, 10)
    return dict(normal_train=train_check[:8], reverse_train=train_check[8:], normal_dev=dev_check,
                reverse_probe=probe_check[:5], cycle_probe=probe_check[5:])


def _audit(tok, model, views, indices, deadline):
    import torch

    audits = {}
    for name, (rows, features) in views.items():
        chosen = indices[name]
        experiment.check_budget(deadline)
        native = experiment.official_features(tok, model, [rows[i] for i in chosen])
        if any(not torch.equal(q, features[i][0]) or not torch.equal(k, features[i][1])
               for i, (q, k) in zip(chosen, native, strict=True)):
            raise ValueError(f"Native FP32 query/option parity failed for the {name} view")
        audits[name] = dict(indices=chosen, rows=len(chosen), exact_fp32=True)
    if sum(audit["rows"] for audit in audits.values()) != 32:
        raise ValueError("Expected a 32-board native order-control feature audit")
    return audits


def _snapshot_stamp(snapshot):
    return {name: [str(value[0]), *value[1:]] for name, value in snapshot.items()}


def _pins(legacy, descriptor, snapshot, checkpoint):
    files = legacy["files"]
    head = digest(checkpoint / "head.pt")
    encoder = descriptor["train"]["encoder"]
    if head != ORIGINAL_DIGESTS["head.pt"] or files["checkpoint/head.pt"] != head:
        raise ValueError("Order control requires the pinned official head and encoder")
    if set(files) - {"checkpoint/head.pt"} != set(snapshot) or descriptor["dev"]["encoder"] != encoder:
        raise ValueError("The original FP32 encoder identity changed")
    return dict(files=files, head_sha256=head, snapshot=_snapshot_stamp(snapshot),
                environment_sha256=identity(encoder), implementation_sha256=digest(Path(__file__)))


def _validate_report(out, report, inputs, source_chunks, new_rows, train, dev, plan):
    if (report.get("status") != "completed" or report.get("schema_version") != VERSION
            or report.get("inputs_sha256") != identity(inputs)
            or report.get("inputs_file_sha256") != digest(out / "inputs.json")
            or report.get("probe_plan_file_sha256") != digest(out / "probes.json")
            or report.get("half_groups_file_sha256") != digest(out / "half-groups.json")
            or report.get("development_probes") != plan["coverage"]
            or report.get("normal_train_rows") != len(train) or report.get("normal_dev_rows") != len(dev)
            or report.get("view_rows") != inputs["shape"]
            or report.get("original_shards") != source_chunks):
        raise ValueError("Order-control summary does not match the frozen inputs")
    expected_audit = {name: dict(indices=indices, rows=len(indices), exact_fp32=True)
                      for name, indices in _audit_indices(train, dev, plan["indices"]).items()}
    if report.get("native_audit") != expected_audit or set(report["new_shards"]) != set(new_rows):
        raise ValueError("Order-control summary does not match the native audit or views")
    for name, rows in new_rows.items():
        recorded = report["new_shards"][name]
        expected = [info for _, info in _new_chunks(out, name, rows, report["inputs_sha256"])]
        if len(expected) != len(recorded) or any(
                item != {k: shard[k] for k in item} for item, shard in zip(expected, recorded, strict=True)):
            raise ValueError(f"Order-control summary does not match the {name} shard layout")


def _context(config, out, master, train, dev):
    folder = (Path(out) / "views").resolve()
    base, checkpoint = Path(config["base"]), Path(config["checkpoint"])
    descriptor, legacy, source = _source(config, master, train, dev)
    snapshot = feature_cache.frozen_inputs(base, checkpoint)
    pins = _pins(legacy, descriptor, snapshot, checkpoint)
    indices, plan, new_rows, groups, inputs = _inputs(config, master, train, dev, source, pins)
    chunks = _original_chunks(descriptor, config, master, dev, source["legacy_master_key"])
    return folder, descriptor, snapshot, indices, plan, new_rows, groups, inputs, chunks


def _frozen_unchanged(config, snapshot, inputs):
    base, checkpoint = Path(config["base"]), Path(config["checkpoint"])
    if snapshot != feature_cache.frozen_inputs(base, checkpoint) or digest(checkpoint / "head.pt") != inputs["official_encoder"]["head_sha256"]:
        raise ValueError("The official encoder or pointer changed while preparing order views")
    source = inputs["source"]
    for name, sha in source["descriptor_files"].items():
        if digest(Path(source["directory"]) / name) != sha:
            raise ValueError("The original feature cache descriptor changed during order-control preparation")


def verify(config, out, master, train, dev, deadline=float("inf")):
    """Read and validate completed feature artifacts without loading a native model."""
    folder, _, snapshot, _, plan, new_rows, groups, inputs, chunks = _context(config, out, master, train, dev)
    report = _read_json(folder / "report.json")
    for name, value in (("inputs.json", inputs), ("probes.json", plan), ("half-groups.json", groups)):
        if _read_json(folder / name) != value:
            raise ValueError(f"Previously frozen order-control evidence changed: {name}")
    _validate_report(folder, report, inputs, chunks, new_rows, train, dev, plan)
    for shards in (*chunks.values(), *report["new_shards"].values()):
        for shard in shards:
            _check_file(shard, deadline)
    _frozen_unchanged(config, snapshot, inputs)
    return report


def prepare(config, out, master, train, dev, events, deadline):
    """Return aligned native features for training arms and frozen development probes."""
    folder, descriptor, snapshot, indices, plan, new_rows, groups, inputs, chunks = _context(config, out, master, train, dev)
    base, checkpoint = Path(config["base"]), Path(config["checkpoint"])
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "report.json"
    report = _read_json(report_path) if report_path.is_file() else None
    resumed = report is not None
    for name, value in (("inputs.json", inputs), ("probes.json", plan), ("half-groups.json", groups)):
        path = folder / name
        if report is not None and not path.is_file():
            raise ValueError(f"Completed order-control evidence is missing: {path}")
        _lock_json(path, value)
    if report is not None:
        _validate_report(folder, report, inputs, chunks, new_rows, train, dev, plan)

    experiment.check_budget(deadline)
    from . import native

    events.emit("loading_order_encoder")
    tok, model, meta = native.local_model(base, checkpoint, config["device"])
    if model.training or model.head.training or any(p.requires_grad for p in model.parameters()) or model.head.temperature != 1.0:
        raise ValueError("Order-control features require the fully frozen official FP32 model")
    encoder = native._encoding_identity(tok, model, meta, config["device"])
    encoder["experiment_extraction"] = dict(mode="official_probs_head_inputs", batch_size=1,
                                            source=inspect.getsource(experiment.official_features))
    if encoder != descriptor["train"]["encoder"]:
        raise ValueError("Order-control native encoder or runtime differs from the legacy FP32 cache")
    lock = {"splits": {name: {"sha256": inputs["source"]["data_files"][name + ".jsonl"]} for name in ("train", "dev")}}
    legacy_key = feature_cache.cache_key(snapshot, lock, dict(train=master, dev=dev), encoder)
    if legacy_key != inputs["source"]["legacy_master_key"]:
        raise ValueError("Original encoder files or master/development records differ from the legacy FP32 cache")
    _frozen_unchanged(config, snapshot, inputs)

    width, device = model.lm.config.hidden_size, config["device"]
    normal_train, normal_dev = _legacy_features(chunks, master, dev, indices, width, device, events, deadline)
    features, added = {}, {}
    frozen_key = identity(inputs)
    for name, rows in new_rows.items():
        approved = report["new_shards"][name] if report is not None else None
        features[name], added[name] = _fresh_features(folder, name, rows, frozen_key, tok, model, device,
                                                      events, deadline, approved)
    if report is None:
        audited = _audit(tok, model, {"normal_train": (train, normal_train), "normal_dev": (dev, normal_dev),
                                    **{name: (rows, features[name]) for name, rows in new_rows.items()}},
                         _audit_indices(train, dev, plan["indices"]), deadline)
        _frozen_unchanged(config, snapshot, inputs)
        report = dict(status="completed", schema_version=VERSION, inputs_sha256=frozen_key,
                      inputs_file_sha256=digest(folder / "inputs.json"),
                      probe_plan_file_sha256=digest(folder / "probes.json"),
                      half_groups_file_sha256=digest(folder / "half-groups.json"),
                      development_probes=plan["coverage"], native_audit=audited,
                      original_shards=chunks, new_shards=added, normal_train_rows=len(normal_train),
                      normal_dev_rows=len(normal_dev), view_rows=inputs["shape"])
        write(report_path, report)
    else:
        _frozen_unchanged(config, snapshot, inputs)
    del tok, model
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
    events.emit("order_views_verified", rows=sum(inputs["shape"].values()), probes=len(plan["indices"]),
                native_audit_rows=sum(audit["rows"] for audit in report["native_audit"].values()), resumed=resumed)
    probe_orders = {order: (new_rows[order + "_probe"], features[order + "_probe"]) for order in ("reverse", "cycle")}
    return normal_train, features["reverse_train"], normal_dev, plan["indices"], probe_orders, report

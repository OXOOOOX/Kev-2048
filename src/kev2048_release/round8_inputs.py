"""Read the byte-verified Round 7 scale-4000 inputs without running an encoder."""

import json
from pathlib import Path

from . import experiment, feature_cache
from .data import digest, read
from .preparation import identity


SIZES = (1000, 2000, 4000, 6000, 8000)
TRAIN_ROWS = 4000
SHARD_ROWS = 512


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checked(path, *expected):
    sha = digest(path)
    if any(sha != expected_sha for expected_sha in expected):
        raise ValueError(f"Archived input fingerprint differs: {path}")
    return path


def _panels(source, manifest, artifacts, references):
    data = source / "data"
    union, index, selected = None, None, None
    for size in reversed(SIZES):
        entry = manifest["datasets"][str(size)]
        train_path, index_path = data / f"train-{size}.jsonl", data / f"train-{size}-index.json"
        if (entry["rows"] != size or Path(entry["train_file"]).resolve() != train_path
                or Path(entry["index_file"]).resolve() != index_path):
            raise ValueError(f"Archived dataset paths or count differ for {size}")
        def checked(path, field):
            rel = path.relative_to(source).as_posix()
            return _checked(path, entry[field], manifest["artifacts"][path.name],
                            artifacts[rel], references[str(path)])

        rows = read(checked(train_path, "train_sha256"))
        pointers = _json(checked(index_path, "index_sha256"))
        if (len(rows) != size or len(pointers) != size
                or (union is not None and (rows != union[:size] or pointers != index[:size]))):
            raise ValueError(f"Archived boards or mappings are not the exact ordered {size} prefix")
        if union is None:
            union, index = rows, pointers
        if size == TRAIN_ROWS:
            selected = rows
    return selected, union, index


def _mixed_rows(rows, index, master, independent):
    origin = {"master": master, "independent": independent}
    used = set()
    mapping, fresh = [], []
    for row, ref in zip(rows, index, strict=True):
        name, i = ref["source"], ref["index"]
        if (set(ref) != {"source", "index"} or name not in origin or type(i) is not int
                or not 0 <= i < len(origin[name]) or (name, i) in used or row != origin[name][i]):
            raise ValueError("Archived mixed row does not match its unique source index")
        used.add((name, i))
        mapping.append(i if name == "master" else None)
        if name == "independent":
            fresh.append(row)
    if len(fresh) != len(independent) or mapping[:TRAIN_ROWS].count(None) != 32:
        raise ValueError("The union must include all 64 independent rows and 32 in the 4k prefix")
    return mapping, fresh


def _read_split(split, rows, descriptor, saved, cache_root, references, width, deadline):
    master_key = descriptor["master_key"]
    if (descriptor["split"] != split or len(rows) != descriptor["rows"]
            or saved != dict(rows=len(rows), master_key=master_key,
                            shards={chunk["path"]: chunk["file_sha256"] for chunk in descriptor["chunks"]})):
        raise ValueError(f"Archived feature manifest and cache descriptor disagree for {split}")

    features = []
    for chunk in descriptor["chunks"]:
        experiment.check_budget(deadline)
        offset = len(features)
        board_slice = rows[offset:offset + SHARD_ROWS]
        path = Path(chunk["path"]).resolve()
        expected_path = cache_root / master_key / f"{split}-{offset:05d}.features"
        key = identity(dict(master=master_key, split=split, offset=offset, count=len(board_slice), format=1))
        if (not board_slice or path != expected_path or not path.is_relative_to(cache_root)
                or chunk["offset"] != offset or chunk["rows"] != len(board_slice) or chunk["key"] != key):
            raise ValueError(f"Archived {split} shard placement or key changed: {path}")
        _checked(path, chunk["file_sha256"], references[str(path)])
        pairs, error = feature_cache.read_features(path, key, [len(row["valid_moves"]) for row in board_slice],
                                                    width, "cpu")
        if error:
            raise ValueError(f"Unreadable archived {split} shard: {path}: {error}")
        features.extend(pairs)
    if len(features) != len(rows):
        raise ValueError(f"Archived {split} shards do not cover every row")
    return features


def _on_device(features, device):
    import torch

    if torch.device(device).type == "cpu":
        return features
    queries, options = zip(*features, strict=True)
    qs = torch.stack(queries).to(device).unbind()
    ks = torch.cat(options).to(device).split([len(values) for values in options])
    return list(zip(qs, ks, strict=True))


def load_features(source_run, config, device, deadline):
    """Return the original 4k train and fixed 2k dev rows with their sealed FP32 features."""
    from . import round7_fit

    source = Path(source_run).resolve()
    experiment.check_budget(deadline)
    result = _json(source / "result.json")
    artifacts = result["artifacts"]
    resolved = _json(_checked(source / "resolved-config.json", artifacts["resolved-config.json"]))
    run_identity = identity({key: value for key, value in resolved.items() if key != "identity"})
    original = resolved["config"]
    if (result["status"] != "completed" or result["identity"] != run_identity
            or resolved["identity"] != run_identity or result["sizes"] != list(SIZES)
            or result["final_test_seeds_used"] != 0 or resolved["final_test_seeds_used"] != 0):
        raise ValueError("Expected the sealed completed Round 7 scale run")
    for name in ("data", "feature_cache", "cache_run", "base", "checkpoint", "preparation"):
        if name in config and Path(config[name]).resolve() != Path(original[name]).resolve():
            raise ValueError(f"Recheck config differs from the archived path: {name}")
    references = resolved["references"]
    training = _json(_checked(source / "training-result.json", artifacts["training-result.json"]))
    if training != result["training"] or training["identity"] != run_identity:
        raise ValueError("Archived scale training evidence changed")

    manifest_path = source / "data" / "manifest.json"
    manifest = _json(_checked(manifest_path, artifacts["data/manifest.json"], references[str(manifest_path)]))
    if (manifest["status"] != "completed" or manifest["sizes"] != list(SIZES)
            or manifest["final_test_seeds_used"] != 0 or manifest["nested"] != "common_ordered_prefix"
            or manifest["identity"] != identity({k: v for k, v in manifest.items() if k != "identity"})):
        raise ValueError("Expected the original nested Round 7 dataset manifest")
    train, union, index = _panels(source, manifest, artifacts, references)

    original_data = Path(original["data"])
    independent_path = source / "data" / "independent-boards.jsonl"
    master_path, dev_path = original_data / "train.jsonl", original_data / "dev.jsonl"
    if any(Path(manifest[key]).resolve() != path for key, path in
           (("master_file", master_path), ("dev_file", dev_path), ("independent_file", independent_path))):
        raise ValueError("Archived source row paths differ")
    master = read(_checked(master_path, manifest["master_sha256"], resolved["data_files"]["train.jsonl"]))
    dev = read(_checked(dev_path, manifest["dev_sha256"], resolved["data_files"]["dev.jsonl"]))
    independent = read(_checked(independent_path, manifest["independent_sha256"],
                                manifest["artifacts"][independent_path.name], artifacts["data/independent-boards.jsonl"]))
    if (len(master), len(dev), len(independent)) != (8000, 2000, 64):
        raise ValueError("Archived master, development or independent row count differs")
    mapping, fresh = _mixed_rows(union, index, master, independent)

    cache_path = Path(original["cache_run"]) / "feature-cache.json"
    cache = _json(_checked(cache_path, references[str(cache_path)]))
    feature_names = ("feature-input-lock.json", "feature-lock.json", "feature-manifest.json")
    inputs, lock, features = [
        _json(_checked(source / "features" / name, artifacts[f"features/{name}"],
                       training["artifacts"][f"features/{name}"])) for name in feature_names
    ]
    expected = dict(schema_version=1, identity=run_identity, master_rows_sha256=round7_fit._rows_hash(master),
                    union_rows_sha256=round7_fit._rows_hash(union), dev_rows_sha256=round7_fit._rows_hash(dev),
                    mapping_sha256=round7_fit._json_hash(mapping), source_cache_sha256=round7_fit._json_hash(cache),
                    fresh_rows_sha256=round7_fit._rows_hash(fresh))
    if (inputs != expected or lock != features
            or any(features[key] != value for key, value in expected.items() if key != "source_cache_sha256")):
        raise ValueError("Archived feature locks do not describe the verified row order and cache")
    arm_name = f"arms/scale-{TRAIN_ROWS}/input-lock.json"
    arm = _json(_checked(source / arm_name, artifacts[arm_name], training["artifacts"][arm_name]))
    if (arm["identity"] != run_identity or arm["arm"] != f"scale-{TRAIN_ROWS}" or arm["rows"] != TRAIN_ROWS
            or arm["feature_manifest_sha256"] != artifacts["features/feature-manifest.json"]
            or arm["dev_rows_sha256"] != expected["dev_rows_sha256"]
            or arm["train_rows_sha256"] != round7_fit._rows_hash(train)):
        raise ValueError("Original 4k fit data lock differs from the verified prefix")

    model_config = _json(_checked(Path(original["base"]) / "config.json", resolved["files"]["base/config.json"]))
    width = model_config["text_config"]["hidden_size"]
    cache_root = Path(original["feature_cache"])
    train_cache = _read_split("train", master, cache["train"], features["source_cache"]["train"],
                              cache_root, references, width, deadline)
    dev_features = _read_split("dev", dev, cache["dev"], features["source_cache"]["dev"],
                               cache_root, references, width, deadline)
    new = features["new_union_cache"]
    # The independent shard is in union encounter order, as in the original fit.
    key = identity(dict(schema_version=1, master_key=cache["train"]["master_key"], rows_sha256=identity(fresh)))
    if new["key"] != key or new["rows"] != len(fresh):
        raise ValueError("Archived independent shard key or row count differs")
    experiment.check_budget(deadline)
    new_path = _checked(source / "features" / "new.features", new["file_sha256"],
                        artifacts["features/new.features"], training["artifacts"]["features/new.features"])
    pairs, error = feature_cache.read_features(new_path, key, [len(row["valid_moves"]) for row in fresh], width, "cpu")
    if error:
        raise ValueError(f"Unreadable archived independent shard: {error}")
    fresh_features = iter(pairs)
    all_features = [train_cache[i] if i is not None else next(fresh_features) for i in mapping]
    for split, values in (("train", all_features), ("dev", dev_features)):
        experiment.check_budget(deadline)
        # The original CUDA-to-CPU copy serialized each row with independent storage.
        expected_sha = round7_fit._features_hash([(q.clone(), k.clone()) for q, k in values])
        if expected_sha != features[f"{split}_features_sha256"]:
            raise ValueError(f"Archived ordered {split} feature tensor hash differs")
    experiment.check_budget(deadline)
    return train, dev, _on_device(all_features[:TRAIN_ROWS], device), _on_device(dev_features, device)

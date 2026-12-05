"""Paired, resumable gameplay development evaluation; final seeds are excluded."""
from collections import Counter, OrderedDict
import copy
import gc
import json
import math
import os
from pathlib import Path
import re
import time

from .assets import FILES, ORIGINAL_DIGESTS
from .data import digest, read, write
from .experiment import Events, completed_trial, frozen_identity, official_features, stratified_indices
from .game import legal, nested
from .gameplay_episode import Episode
from .preparation import Budget, RunLock, identity, load_plan, runtime_identity, stop_reason


class BudgetStop(RuntimeError):
    pass


def check_deadline(deadline):
    if time.time() >= deadline:
        raise BudgetStop("Gameplay budget reached; complete and partial episodes are preserved")


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = {"schema_version", "preparation", "experiment", "base", "official", "device", "threads",
            "requested_batch_size", "feature_lru_size", "seed_group_size", "max_runtime_seconds"}
    if set(config) != keys or config["schema_version"] != 1 or config["device"] != "cuda":
        raise ValueError("Expected gameplay schema v1 with explicit CUDA FP32")
    for key in ("preparation", "experiment", "base", "official"):
        config[key] = str(Path(config[key]).resolve())
    for key in ("threads", "feature_lru_size", "seed_group_size", "max_runtime_seconds"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("Expected positive integer: " + key)
    if config["requested_batch_size"] != 8 or config["seed_group_size"] > 32:
        raise ValueError("Use the planned batch-8 gate and at most 32 active seed triplets")
    if config["feature_lru_size"] < config["seed_group_size"] * 3:
        raise ValueError("Feature LRU must hold one complete active group")
    return config


def development_seeds(plan):
    groups = plan["seeds"]
    seeds = groups["gameplay_dev"]
    if len(seeds) != 100 or len(set(seeds)) != 100 or len(groups["final_test"]) != 500:
        raise ValueError("Expected 100 reserved development and 500 final seeds")
    forbidden = {s for name, values in groups.items() if name != "gameplay_dev" for s in values}
    if forbidden.intersection(seeds):
        raise ValueError("Gameplay development seeds overlap another reserved pool")
    if plan["cap"] != 5000 or plan["target_tile"] != 2048:
        raise ValueError("Unexpected game stopping protocol")
    return seeds


def resolve_inputs(config, out, resume):
    preparation = Path(config["preparation"])
    plan = load_plan(preparation)
    seeds = development_seeds(plan)
    training = Path(config["experiment"])
    result = json.loads((training / "result.json").read_text())
    training_config = json.loads((training / "resolved-config.json").read_text())
    if result["status"] != "completed" or result["identity"] != training_config["identity"]:
        raise ValueError("A completed, identified board-development experiment is required")
    ranked = sorted(result["trials"], key=lambda r: (r["best_dev_teacher_loss"], r["trial"]))
    if [x["trial"] for x in result["finalists"]] != [x["trial"] for x in ranked[:2]]:
        raise ValueError("Finalists do not match the locked development-loss ranking")
    arms = {"official": Path(config["official"])}
    if len(result["finalists"]) != 2:
        raise ValueError("Expected exactly two selected candidates")
    for finalist in result["finalists"]:
        name = finalist["trial"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name) or name in arms:
            raise ValueError("Candidate IDs must be unique safe directory names")
        trial = training / finalist["trial"]
        if completed_trial(trial, result["identity"]) is None:
            raise ValueError("A selected trial is missing its completed validation report")
        checkpoint = trial / "checkpoint"
        if checkpoint.resolve() != Path(finalist["checkpoint"]).resolve():
            raise ValueError("Unexpected candidate checkpoint location")
        arms[finalist["trial"]] = checkpoint
    snapshot, base_hashes = frozen_identity(Path(config["base"]), arms["official"])
    if digest(arms["official"] / "head.pt") != ORIGINAL_DIGESTS["head.pt"]:
        raise ValueError("Official baseline head is not the pinned release")
    files = {arm: {name: digest(folder / name) for name in ("head.pt", *FILES)}
             for arm, folder in arms.items()}
    for arm in arms:
        if any(files[arm][name] != files["official"][name] for name in FILES):
            raise ValueError("Shared encoder requires identical adapters and tokenizers")
    code = {name: digest(Path(__file__).with_name(name)) for name in
            ("gameplay.py", "gameplay_episode.py", "gameplay_metrics.py", "experiment.py", "native.py", "game.py")}
    resolved = dict(schema_version=1, config=config, seeds=seeds, screening_seeds=seeds[:30],
        final_seed_list_sha256=identity(plan["seeds"]["final_test"]), final_test_seeds_used=0,
        plan_sha256=digest(preparation / "plan.json"), training_identity=result["identity"],
        training_result_sha256=digest(training / "result.json"), frozen_files=base_hashes,
        checkpoints={arm: str(folder.resolve()) for arm, folder in arms.items()}, checkpoint_files=files,
        implementation_sha256=code, runtime=runtime_identity(), cap=5000, target_tile=2048,
        dtype="fp32", temperature=1.0, selection=["reach_2048", "reach_1024", "reach_512", "score_median"],
        inference_policy="official_prefix_single_with_batch8_diagnostic_gate",
        comparison="same reserved seeds; randomness can diverge after policy trajectories diverge")
    resolved["identity"] = identity(resolved)
    target = out / "resolved-config.json"
    if resume:
        if json.loads(target.read_text()) != resolved:
            raise ValueError("Gameplay inputs, code or runtime changed; use a new run")
    else:
        write(target, resolved)
    return resolved, arms, snapshot


def batch_gate(reference, candidate, rows):
    maximum = 0.0
    disagreements = 0
    for actual, proposed, row in zip(reference, candidate, rows, strict=True):
        if len(actual) != len(proposed) or len(actual) != len(row["valid_moves"]):
            raise ValueError("Batch parity dimensions differ")
        if not all(math.isfinite(p) for p in (*actual, *proposed)):
            raise ValueError("Nonfinite batch probability")
        maximum = max(maximum, max(abs(a-b) for a, b in zip(actual, proposed, strict=True)))
        disagreements += max(range(len(actual)), key=actual.__getitem__) != max(range(len(proposed)), key=proposed.__getitem__)
    return dict(rows=len(rows), max_abs_probability_error=maximum, argmax_disagreements=disagreements,
                passed=maximum <= 1e-5 and disagreements == 0)


def load_models_and_gate(config, resolved, arms, out, events, deadline):
    import torch
    from . import native, feature_cache
    training = Path(config["experiment"])
    source = json.loads((training / "resolved-config.json").read_text())
    data_root = Path(source["config"]["data"])
    if digest(data_root / "dev.jsonl") != source["data_files"]["dev.jsonl"]:
        raise ValueError("Parity development data changed")
    rows = read(data_root / "dev.jsonl")
    cache = json.loads((training / "feature-cache.json").read_text())["dev"]
    if cache["encoder"]["experiment_extraction"]["mode"] != "official_probs_head_inputs":
        raise ValueError("Parity references must use official serving-path features")
    features = []
    for chunk in cache["chunks"]:
        if digest(chunk["path"]) != chunk["file_sha256"]:
            raise ValueError("Parity feature cache changed")
        part = rows[chunk["offset"]:chunk["offset"]+chunk["rows"]]
        loaded, error = feature_cache.read_features(Path(chunk["path"]), chunk["key"],
            [len(row["valid_moves"]) for row in part], 1024, config["device"])
        if error:
            raise ValueError("Invalid parity feature cache: " + error)
        features.extend(loaded)
    indices = sorted(set(stratified_indices(rows, 32) + stratified_indices(rows, 128)))
    probe_rows = [rows[i] for i in indices]
    probe_features = [features[i] for i in indices]
    heads, reload_checks = {}, {}
    tok = model = baseline_meta = None
    for arm, folder in arms.items():
        check_deadline(deadline)
        events.emit("loading_model", arm=arm)
        loaded_tok, loaded_model, loaded_meta = native.local_model(Path(config["base"]), folder, config["device"])
        if any(p.requires_grad for p in loaded_model.parameters()) or loaded_model.head.temperature != 1.0:
            raise ValueError("Gameplay models must be frozen with temperature 1")
        reload_checks[arm] = native.parity(loaded_tok, loaded_model, probe_rows, probe_features)
        heads[arm] = copy.deepcopy(loaded_model.head).requires_grad_(False).eval()
        if arm == "official":
            tok, model = loaded_tok, loaded_model
            baseline_meta = loaded_meta
        else:
            del loaded_tok, loaded_model
            gc.collect()
            torch.cuda.empty_cache()
    check_deadline(deadline)
    full_row_features = []
    for offset in range(0, len(probe_rows), 8):
        check_deadline(deadline)
        full_row_features.extend(native.hidden(tok, model, probe_rows[offset:offset+8]))
    checks = {}
    with torch.no_grad():
        for arm, head in heads.items():
            reference = [head(q, k).softmax(-1).cpu().tolist() for q, k in probe_features]
            proposed = [head(q, k).softmax(-1).cpu().tolist() for q, k in full_row_features]
            checks[arm] = batch_gate(reference, proposed, probe_rows)
    # A full-row batch can pass finite probes yet differ on a later board or
    # after resume changes its padding group. Keep gameplay/cache inputs on
    # the actual serving path so replay does not depend on batch membership.
    selected = 1
    protocol = dict(identity=resolved["identity"], requested_batch_size=8, selected_batch_size=selected,
        mode="official_prefix_single", batch_parity=checks,
        official_reload=reload_checks, probe_indices=indices,
        encoder=native._encoding_identity(tok, model, baseline_meta, config["device"]),
        probe_sha256=identity(probe_rows), shared_frozen_encoder=True,
        fallback_reason=("At least one candidate failed; all arms use the same official serial path"
                         if not all(check["passed"] for check in checks.values()) else
                         "Full-row probes passed, but exact resume and board-only cache reuse require serving-path inputs"))
    path = out / "inference-plan.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Inference gate changed on resume")
    write(path, protocol)
    events.emit("inference_gate", batch_size=selected, mode=protocol["mode"], checks=checks)
    return tok, model, heads, protocol


class PolicyEngine:
    """Bounded feature reuse across identical boards, with separate frozen heads."""
    def __init__(self, tokenizer, model, heads, batch_size, capacity, deadline):
        if batch_size != 1:
            raise ValueError("Resumable gameplay requires official prefix inputs")
        self.tokenizer, self.model, self.heads = tokenizer, model, heads
        self.batch_size, self.capacity, self.deadline = batch_size, capacity, deadline
        self.cache = OrderedDict()
        self.encoded = self.hits = 0

    def predict(self, requests):
        import torch
        keys = [tuple(episode.game.state) for _, episode in requests]
        counts = Counter(keys)
        cached = set(self.cache)
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        costs = {}
        for offset in range(0, len(missing), 8):
            check_deadline(self.deadline)
            part = missing[offset:offset+8]
            rows = [dict(board=nested(key), valid_moves=legal(key)) for key in part]
            started = time.perf_counter()
            features = official_features(self.tokenizer, self.model, rows)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            for key, pair in zip(part, features, strict=True):
                if not all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in pair):
                    raise ValueError("Invalid gameplay encoder features")
                self.cache[key] = pair
                costs[key] = elapsed / len(part) / counts[key]
            self.encoded += len(part)
        outputs = []
        with torch.no_grad():
            for (arm, episode), key in zip(requests, keys, strict=True):
                self.cache.move_to_end(key)
                started = time.perf_counter()
                q, k = self.cache[key]
                probabilities = self.heads[arm](q, k).softmax(-1).cpu().tolist()
                options = legal(key)
                action = options[max(range(len(options)), key=probabilities.__getitem__)]
                outputs.append((action, dict(zip(options, probabilities, strict=True)),
                                costs.get(key, 0) + time.perf_counter()-started, key in cached))
                self.hits += int(key in cached)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return outputs


def collect_results(out, resolved):
    arms = {arm: [] for arm in resolved["checkpoints"]}
    for arm in arms:
        for seed in resolved["seeds"]:
            path = out / arm / str(seed)
            if (path / "result.json").exists():
                episode = Episode(path, seed, episode_metadata(resolved, arm), cap=resolved["cap"])
                arms[arm].append(episode.completed)
    return arms


def episode_metadata(resolved, arm):
    return dict(run_identity=resolved["identity"], arm=arm, split="gameplay_dev",
                checkpoint_head_sha256=resolved["checkpoint_files"][arm]["head.pt"],
                device="cuda", dtype="fp32", temperature=1.0)


def finish_report(out, resolved, protocol, results):
    from .gameplay_metrics import summarize
    if any(len(episodes) != 100 for episodes in results.values()):
        raise ValueError("Cannot publish completed comparison before all 300 games finish")
    report = dict(status="completed", identity=resolved["identity"], inference=protocol,
        results=results, summary=summarize(results, baseline="official"), final_test_seeds_used=0,
        total_completed_games=300, gameplay_dev_seeds_used=100, target_tile=2048, cap=5000,
        interpretation="Development comparison and model selection only; not a final success-rate acceptance test")
    progress = read(out / "progress.jsonl")
    report["runtime_errors"] = [event for event in progress if event["phase"] == "error"]
    report["budget_stops"] = sum(event["phase"] == "budget_stop" for event in progress)
    report["episode_result_sha256"] = {str((out / arm / str(r["seed"]) / "result.json").relative_to(out)):
        digest(out / arm / str(r["seed"]) / "result.json") for arm, episodes in results.items() for r in episodes}
    write(out / "result.json", report)
    return report


def validate_completed(out, resolved, protocol, results, old):
    from .gameplay_metrics import summarize
    expected_hashes = {str((out / arm / str(r["seed"]) / "result.json").relative_to(out)):
        digest(out / arm / str(r["seed"]) / "result.json") for arm, episodes in results.items() for r in episodes}
    if (old.get("identity") != resolved["identity"] or protocol.get("identity") != resolved["identity"]
            or old.get("results") != results or old.get("inference") != protocol
            or old.get("episode_result_sha256") != expected_hashes
            or old.get("summary") != summarize(results, baseline="official")
            or old.get("total_completed_games") != 300 or old.get("final_test_seeds_used") != 0):
        raise ValueError("Completed gameplay report no longer matches the replayed episodes")


def run(config_path, out, resume=False, seconds=None):
    config = load_config(config_path)
    out = Path(out).resolve()
    if resume:
        if not (out / "resolved-config.json").is_file():
            raise ValueError("--resume requires initialized gameplay")
    else:
        out.mkdir(parents=True, exist_ok=False)
    limit = config["max_runtime_seconds"] if seconds is None else seconds
    if type(limit) is not int or limit < 1:
        raise ValueError("Runtime seconds must be a positive integer")
    with RunLock(out), Budget(Path(config["preparation"]), "gameplay_development", limit) as budget:
        events = Events(out)
        try:
            resolved, arms, snapshot = resolve_inputs(config, out, resume)
            results = collect_results(out, resolved)
            if all(len(rs) == 100 for rs in results.values()):
                protocol = json.loads((out / "inference-plan.json").read_text())
                if protocol.get("identity") != resolved["identity"]:
                    raise ValueError("Gameplay inference identity changed")
                old = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
                if old and old.get("status") == "completed":
                    validate_completed(out, resolved, protocol, results, old)
                    events.emit("completed", status="completed", resumed=True, games=300)
                    return old
                return finish_report(out, resolved, protocol, results)
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            from . import native, feature_cache
            from types import SimpleNamespace
            native.configure(SimpleNamespace(device="cuda", threads=config["threads"]))
            tok, model, heads, protocol = load_models_and_gate(config, resolved, arms, out, events, budget.deadline)
            engine = PolicyEngine(tok, model, heads, protocol["selected_batch_size"],
                                  config["feature_lru_size"], budget.deadline)
            completed = sum(len(rs) for rs in results.values())
            started = time.perf_counter()
            inference_steps = 0
            last_progress = started
            seeds = resolved["seeds"]
            # Screening is a fixed prefix. All requested candidates and the control continue to 100.
            blocks = [seeds[:30], seeds[30:]]
            for block in blocks:
                for offset in range(0, len(block), config["seed_group_size"]):
                    active = []
                    for seed in block[offset:offset+config["seed_group_size"]]:
                        for arm in arms:
                            episode = Episode(out / arm / str(seed), seed, episode_metadata(resolved, arm), cap=5000)
                            if episode.completed is None:
                                if stop_reason(episode.game, 5000):
                                    results[arm].append(episode.finish())
                                    completed += 1
                                else:
                                    active.append((arm, episode))
                    while active:
                        check_deadline(budget.deadline)
                        predictions = engine.predict(active)
                        next_active = []
                        for (arm, episode), (action, probabilities, elapsed, hit) in zip(active, predictions, strict=True):
                            episode.apply(action, probabilities, inference_seconds=elapsed, cache_hit=hit)
                            inference_steps += 1
                            if stop_reason(episode.game, 5000):
                                record = episode.finish()
                                results[arm].append(record)
                                completed += 1
                                events.emit("episode_completed", arm=arm, seed=record["seed"],
                                    games=completed, total=300, score=record["score"], max_tile=record["max_tile"],
                                    stop=record["stop"], turns=record["turn"])
                            else:
                                next_active.append((arm, episode))
                        active = next_active
                        if time.perf_counter() - last_progress >= 20:
                            now = time.perf_counter()
                            events.emit("gameplay", games=completed, total=300, active_games=len(active),
                                steps=inference_steps, encoded_boards=engine.encoded, lru_hits=engine.hits,
                                decisions_per_second=inference_steps/max(now-started, .001),
                                active_turn_range=[min(e.game.turn for _, e in active), max(e.game.turn for _, e in active)] if active else [])
                            last_progress = now
                if len(block) == 30:
                    from .gameplay_metrics import summarize
                    screening = {arm: [r for r in rs if r["seed"] in seeds[:30]] for arm, rs in results.items()}
                    write(out / "screening-30.json", summarize(screening, baseline="official"))
                    events.emit("screening_completed", games=90, total=300)
            check_deadline(budget.deadline)
            if snapshot != feature_cache.frozen_inputs(Path(config["base"]), Path(config["official"])):
                raise ValueError("Frozen inputs changed during gameplay")
            for arm, folder in arms.items():
                if any(digest(folder / name) != sha for name, sha in resolved["checkpoint_files"][arm].items()):
                    raise ValueError("Checkpoint changed during gameplay: " + arm)
            verified = collect_results(out, resolved)
            check_deadline(budget.deadline)
            report = finish_report(out, resolved, protocol, verified)
            events.emit("completed", status="completed", games=300, total=300)
            return report
        except BudgetStop as error:
            report = dict(status="budget_stopped", reason=str(error), resume_required=True,
                          final_test_seeds_used=0)
            write(out / "result.json", report)
            events.emit("budget_stop", status="stopped")
            return report
        except BaseException as error:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise

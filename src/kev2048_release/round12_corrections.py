"""Compare both heads on fixed positions reached by the original teacher-trained head."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import experiment, improve
from .data import digest, read
from .game import d4, flatten
from .preparation import identity
from .prepared_data import _atomic_jsonl
from .staged_gameplay import read_object


CONTROL = "teacher-4000-kl0"
EARLY_ROWS = 256
SHARD_ROWS = 64


def select(root, baseline, reference):
    """Lock a label-independent panel before the candidate is fitted."""
    folder = root / "matched-corrections"
    folder.mkdir(parents=True, exist_ok=True)
    verification = read_object(reference / "verification.json")
    diag_dir = reference / "diagnosis"
    for name in ("report-30.json", "steps-30.jsonl"):
        if digest(diag_dir / name) != verification["evidence_sha256"]["diagnosis/" + name]:
            raise ValueError("The 30-game teacher diagnoses changed")
    diagnoses = read_object(diag_dir / "report-30.json")
    if diagnoses["seeds"] != list(range(2711239100, 2711239130)) or diagnoses["teacher_depth"] != 3:
        raise ValueError("Expected the original 30 development trajectories")
    steps = {(r["seed"], r["turn"]): r for r in read(diag_dir / "steps-30.jsonl") if r["arm"] == CONTROL}
    dev = Path(read_object(baseline / "resolved-config.json")["config"]["data"]) / "dev.jsonl"
    seen = {d4(flatten(r["board"])) for path in (baseline / "data/train.jsonl", baseline / "data/panel.jsonl", dev)
            for r in read(path)}
    crowded, early = [], defaultdict(list)
    for seed in diagnoses["seeds"]:
        source = baseline if seed < 2711239110 else reference
        path = source / "gameplay" / CONTROL / str(seed) / "moves.jsonl"
        if digest(path) != diagnoses["source_sha256"][str(path)]:
            raise ValueError("Unverified original trajectory in the matched panel")
        for move in read(path):
            step = steps[seed, move["turn"]]
            is_crowded = step["max_tile"] == 128 and step["empty_cells"] <= 2
            if not step["choice"] or (not is_crowded and step["stage"] != "early"):
                continue
            key = d4(flatten(move["before"]))
            if key in seen:
                continue
            seen.add(key)
            if step["action"] != move["action"] or set(step["teacher_values"]) != set(move["legal_moves"]):
                raise ValueError("Teacher labels do not match the archived model action")
            row = dict(episode_seed=seed, turn=move["turn"], board=move["before"], valid_moves=move["legal_moves"],
                       stage=step["stage"], group="crowded_128" if is_crowded else "early",
                       best_actions=step["best_actions"], action_values=step["teacher_values"],
                       baseline_action=move["action"], baseline_probabilities=move["probabilities"])
            if is_crowded:
                crowded.append(row)
            else:
                early[seed].append(row)
    for seed, rows in early.items():
        rows.sort(key=lambda row: identity([96730100, seed, row["turn"]]), reverse=True)
    sample = []
    while len(sample) < EARLY_ROWS:
        before = len(sample)
        for seed in sorted(early):
            if early[seed]:
                sample.append(early[seed].pop())
            if len(sample) == EARLY_ROWS:
                break
        if len(sample) == before:
            raise ValueError("Too few unique early positions for the fixed panel")
    rows = sample + crowded
    path = folder / "boards.jsonl"
    if path.exists():
        if read(path) != rows:
            raise ValueError("The preselected matched development panel differs")
    else:
        _atomic_jsonl(path, rows)
    manifest = dict(rows=len(rows), early=len(sample), crowded_128=len(crowded), seeds=diagnoses["seeds"],
                    boards_sha256=digest(path), prior_diagnoses_sha256=digest(diag_dir / "report-30.json"),
                    sampling="256 early boards, hashed order within seed and round-robin across seeds; every "
                             "eligible max-128 board with at most two empty cells; D4 unique across both groups "
                             "and disjoint from the original 4k train, 2k early stopping and 1k teacher panel",
                    final_test_seeds_used=0)
    improve.lock_json(folder / "selection.json", manifest)
    return manifest


def _outcome(row, action, cutoffs):
    values = row["action_values"]
    gap = max(values.values()) - values[action]
    span = max(values.values()) - min(values.values())
    hit = action in row["best_actions"]
    cost = gap / span if span and not hit else 0.
    return dict(action=action, hit=hit, cost=cost, high=cost >= .5,
                strict_high=cost >= .5 and gap >= cutoffs[row["stage"]])


def _summary(records):
    report = dict(rows=len(records), episodes=len({r["episode_seed"] for r in records}))
    for arm in ("baseline", "candidate"):
        report[arm] = dict(hits=sum(r[arm]["hit"] for r in records), high=sum(r[arm]["high"] for r in records),
                           strict_high=sum(r[arm]["strict_high"] for r in records),
                           mean_cost=mean(r[arm]["cost"] for r in records))
    for key in ("high", "strict_high"):
        report[key + "_cleared"] = sum(r["baseline"][key] and not r["candidate"][key] for r in records)
        report[key + "_introduced"] = sum(r["candidate"][key] and not r["baseline"][key] for r in records)
    return report


def evaluate(out, resolved, deadline):
    """Reuse sealed per-shard predictions and verify control parity against actual play."""
    from . import native, round10_fit
    import torch

    folder = out / "matched-corrections"
    selection = read_object(folder / "selection.json")
    if (selection["boards_sha256"] != digest(folder / "boards.jsonl")
            or selection["boards_sha256"] != resolved["matched_panel_sha256"]):
        raise ValueError("The matched development inputs changed")
    rows = read(folder / "boards.jsonl")
    baseline = Path(resolved["baseline_run"]) / "training/checkpoint"
    candidate = out / "training/checkpoint"
    binding = dict(identity=resolved["identity"], boards_sha256=selection["boards_sha256"],
                   baseline_head_sha256=digest(baseline / "head.pt"), candidate_head_sha256=digest(candidate / "head.pt"))
    improve.lock_json(folder / "checkpoints.json", binding)
    tokenizer = model = reference_head = None
    predictions, files = [], {}
    for start in range(0, len(rows), SHARD_ROWS):
        experiment.check_budget(deadline)
        part = rows[start:start + SHARD_ROWS]
        path = folder / f"predictions-{start:05}.json"
        shard_id = identity([binding, start, part])
        shard = improve.read_json(path)
        if shard is None:
            if (folder / "result.json").exists():
                raise ValueError("A completed matched evaluation is missing predictions")
            if model is None:
                tokenizer, model, _ = native.local_model(Path(resolved["config"]["base"]), candidate, "cuda")
                reference_head, _ = round10_fit._load_head(baseline, "cuda")
            features = experiment.official_features(tokenizer, model, part)
            entries = []
            with torch.inference_mode():
                for row, (q, k) in zip(part, features, strict=True):
                    moves = row["valid_moves"]
                    control = reference_head(q, k).softmax(-1).tolist()
                    probs = model.head(q, k).softmax(-1).tolist()
                    change = max(abs(p - row["baseline_probabilities"][a]) for a, p in zip(moves, control, strict=True))
                    if change > 1e-5 or moves[control.index(max(control))] != row["baseline_action"]:
                        raise ValueError("The reference no longer reproduces its actual gameplay action")
                    entries.append(dict(episode_seed=row["episode_seed"], turn=row["turn"], group=row["group"],
                                        baseline=_outcome(row, row["baseline_action"], resolved["raw_regret_cutoffs"]),
                                        candidate=_outcome(row, moves[probs.index(max(probs))], resolved["raw_regret_cutoffs"]),
                                        candidate_probabilities=probs, control_max_probability_difference=change))
            shard = dict(identity=shard_id, records=entries)
            improve.lock_json(path, shard)
        if shard["identity"] != shard_id or len(shard["records"]) != len(part):
            raise ValueError("Matched panel shard identity or length differs")
        predictions.extend(shard["records"])
        files[path.name] = digest(path)
    result = dict(status="completed", **binding, final_test_seeds_used=0, artifacts=files,
                  max_control_probability_error=max(r["control_max_probability_difference"] for r in predictions),
                  groups={group: _summary([r for r in predictions if r["group"] == group])
                          for group in ("early", "crowded_128")})
    improve.lock_json(folder / "result.json", result)
    return result

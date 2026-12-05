"""Diagnose training-set learnability of the original frozen-feature pointer."""

import argparse
import inspect
import math
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from kev.model import PointerHead

from . import experiment, improve, improve_fit, round10_fit, round15_review, round18_population as population
from .data import digest, read
from .preparation import RunLock, identity
from .prepared_data import _atomic_jsonl
from .round17_diagnosis import _object, _pin, _snapshot


SEEDS = population.SEEDS
GROUP_KEYS = {
    "fit_hard": "hard_train_indices", "fit_easy": "easy_train_indices",
    "internal_holdout_hard": "holdout_hard_indices", "internal_holdout_easy": "holdout_easy_indices",
    "all_max64": "full_max64_indices",
}
ADAM = ("adam_low", "adam_high")
COHORTS = ("hard_only", "mixed")
CERTIFICATES = (*COHORTS, "full_max64")
TARGET = .95
SOURCE_METRICS = {
    96730100: (2312, .8742135314857588, .15671491586975753),
    96731100: (2303, .8737607939578593, .1573381807242986),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bound(out, target):
    files = {}
    plan = _object(files, out / "fit-plan.json")
    preparation = _object(files, out / "plan.json")
    protected = _snapshot(out / "source-snapshot.json", files)
    report = _object(files, out / "population/result.json", plan["population_sha256"])
    split = _object(files, out / "subsets.json", plan["subsets_sha256"])
    for value in (report, split):
        _require(value["identity"] == identity({k: v for k, v in value.items() if k != "identity"}),
                 "Population or subset identity differs")
    _require(report["status"] == "completed" and report["population_rows"] == 502
             and split["status"] == "locked" and split["population_result_sha256"] == plan["population_sha256"]
             and split["population_rows_sha256"] == report["files"]["rows.jsonl"]
             and report["binding"]["protected_files"] == protected and plan["seeds"] == list(SEEDS)
             and plan["cohorts"] == {name: split[name + "_indices"] for name in COHORTS}
             and (plan["kl_weight"], plan["action_cost_weight"], plan["stage_weights"], plan["weight_decay"]) == (0, 0, None, 0)
             and (plan["adam_device"], plan["adam_dtype"], plan["adam_grad_clip"]) == ("cuda", "float32", 1)
             and (plan["adam_updates"], plan["adam_check_every"], plan["adam_checkpoint_every"]) == (1000, 25, 250)
             and plan["adam_methods"] == {"adam_low": {"lr": 8e-6}, "adam_high": {"lr": 3e-4}}
             and plan["success"]["no_best_checkpoint_selection"] and plan["final_test_pool_size"] == 500
             and not any(plan[key] for key in ("final_test_seeds_used", "fresh_games",
                                               "development_rows_used_for_fit", "development_rows_evaluated")),
             "The locked fit design differs from the approved training-only comparison")
    for path, sha in report["binding"]["inputs_sha256"].items():
        _pin(files, path, sha)
    for name, sha in report["files"].items():
        _pin(files, out / "population" / name, sha)
    source = Path(preparation["source_run"]).resolve()
    continued = _object(files, source / "continuation/result.json")
    _require(continued["identity"] == report["binding"]["continuation_identity"],
             "Population and source continuation disagree")
    refs = population._source_refs(source, continued, files)
    starts = {str(seed): refs[seed, 50] for seed in SEEDS}
    r16 = Path(_object(files, source / "plan.json")["source_run"])
    r15 = Path(_object(files, r16 / "plan.json")["source_run"])
    sources = {k: Path(v).resolve() for k, v in _object(files, r15 / "resolved-config.json")["sources"].items()
               if k in {"teacher", "onpolicy", "restored"}}
    for root in (*sources.values(), source):
        _require(not (root.is_relative_to(out) or out.is_relative_to(root)), "The diagnostic overlaps an archive")
    for path in (Path(__file__), Path(__file__).resolve().parents[2] / "tests/test_round18_fit.py",
                 Path(inspect.getfile(PointerHead)), Path(inspect.getfile(torch.optim.LBFGS)),
                 Path(inspect.getfile(torch.optim.AdamW))):
        _pin(files, path)
    policy = _object(files, source / "continuation/resolved-config.json")
    binding = dict(schema_version=1, input_sha256=files, source_e50=starts, protected_files=protected,
                   r14_row_sha256=report["binding"]["original_train_rows_sha256"],
                   sources={k: str(v) for k, v in sources.items()}, torch_version=str(torch.__version__),
                   final_test_seed_list_sha256=policy["final_seed_list_sha256"], final_test_seeds_used=0)
    binding["identity"] = identity(binding)
    improve.lock_json(target / "resolved-config.json", binding)
    return binding, plan, split


def _training_only(binding, split, plan):
    restored = Path(binding["sources"]["restored"])
    paths = {name: Path(run) / "data/train.jsonl" for name, run in binding["sources"].items()}
    raw = {name: path.read_bytes().splitlines(keepends=True) for name, path in paths.items()}
    rows = read(paths["restored"])
    indices = set(improve.read_json(restored / "data/manifest.json")["restored_indices"])
    _require(len(rows) == 4000 and all(len(value) == 4000 for value in raw.values())
             and len(indices) == 203 and indices.issubset(range(4000))
             and round10_fit._rows_hash(rows) == binding["r14_row_sha256"]
             and all(row["split"] == "train" for row in rows), "The R14 training set changed")
    for i, line in enumerate(raw["restored"]):
        origin = "teacher" if i in indices else "onpolicy"
        _require(line == raw[origin][i], f"The exact R14 feature source row differs at {i}")
    pools = {kind: round15_review.archived(Path(binding["sources"][kind]), "train", "cpu")
             for kind in ("teacher", "onpolicy")}
    features = []
    for i, row in enumerate(rows):
        originals, candidates = pools["teacher" if i in indices else "onpolicy"]
        _require(row == originals[i], f"The feature source metadata differs at {i}")
        features.append(candidates[i])
    groups = {name: split[key] for name, key in GROUP_KEYS.items()}
    max64 = [i for i, row in enumerate(rows) if row["max_tile"] == 64]
    _require(len(max64) == 502 and groups["all_max64"] == max64, "The full max64 cohort differs")
    core = list(groups.values())[:-1]
    _require(sum(map(len, core)) == len(set(i for group in core for i in group))
             and all(set(group).issubset(max64) and group for group in core), "The locked subsets overlap or escape max64")
    held = {rows[i]["episode_id"] for group in core[2:] for i in group}
    _require(held == set(split["holdout_episode_ids"])
             and all(rows[i]["episode_id"] not in held for group in core[:2] for i in group)
             and plan["cohorts"]["hard_only"] == core[0]
             and set(plan["cohorts"]["mixed"]) == set(core[0]).union(core[1]), "The locked episode partition differs")
    groups["non64_training"] = [i for i, row in enumerate(rows) if row["max_tile"] != 64]
    groups["all_training"] = list(range(len(rows)))
    return rows, features, groups


def _source_weights(binding, seed):
    ref = binding["source_e50"][str(seed)]
    source = torch.load(ref["path"], map_location="cpu", weights_only=True)
    state = source["state"]
    values = state["head_state"]
    _require(source["identity"] == ref["identity"] and state["history"][-1]["epoch"] == 50
             and state["next_epoch"] == 51 and state["config"]["seed"] == seed
             and round10_fit._state_hash(values) == ref["head_sha256"]
             and all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in values.values()),
             "The starting head is not the actual sealed epoch50 state")
    return values


def _head(weights, device="cpu", dtype=torch.float32):
    dims = weights["q.weight"].shape
    model = PointerHead(dims[1], dims[0]).to(device=device, dtype=dtype)
    model.load_state_dict(weights)
    return model


def _choose(values, indices):
    return [values[i] for i in indices]


class FullBatch:
    """Pack the actual legal options while evaluating the original CE."""

    def __init__(self, rows, features):
        self.queries = torch.stack([q for q, _ in features])
        self.options = torch.cat([k for _, k in features])
        counts = [len(k) for _, k in features]
        device = self.queries.device
        width = max(counts)
        self.owner = torch.repeat_interleave(torch.arange(len(counts), device=device),
                                             torch.tensor(counts, device=device))
        self.valid = torch.arange(width, device=device)[None, :] < torch.tensor(counts, device=device)[:, None]
        self.best = torch.tensor(
            [[key in row["best_actions"] for key in row["valid_moves"]] + [False] * (width - n)
             for row, n in zip(rows, counts, strict=True)], device=device)
        _require(bool(self.best.any(-1).all()) and bool((self.best <= self.valid).all()), "Invalid best-action mask")

    def __call__(self, head):
        values = head.many(self.queries, self.options, self.owner)
        raw = values.new_full(self.best.shape, -torch.inf).masked_scatter(self.valid, values)
        lp = raw.log_softmax(-1)
        losses = (-torch.logsumexp(lp.masked_fill(~self.best, -torch.inf), dim=-1)).clamp_min(0)
        return losses.masked_fill((self.best == self.valid).all(-1), 0).mean()


def _feature_view(features, device, dtype=torch.float32):
    return [(q.to(device=device, dtype=dtype), k.to(device=device, dtype=dtype)) for q, k in features]


def _lse(values):
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in values))


def _record(index, row, logits, probs):
    moves = row["valid_moves"]
    _require(len(moves) == len(logits) == len(probs) and all(map(math.isfinite, logits + probs)),
             "The FP32 replay produced a nonfinite or invalid prediction")
    best = [i for i, move in enumerate(moves) if move in row["best_actions"]]
    others = [i for i in range(len(moves)) if i not in best]
    chosen = max(range(len(moves)), key=probs.__getitem__)
    margin = max(logits[i] for i in best) - max(logits[i] for i in others) if others else None
    costs = improve_fit.action_costs(row)
    gap = max(row["action_values"].values()) - row["action_values"][moves[chosen]]
    threshold = round15_review.CUTOFFS.get(row["stage"])
    ordered = sorted(logits, reverse=True)
    return dict(index=index, valid_moves=moves, predicted=moves[chosen], probabilities=probs, raw_legal_logits=logits,
                best_hit=chosen in best, teacher_loss=_lse(logits) - _lse([logits[i] for i in best]),
                normalized_cost=costs[chosen], strict_error=(costs[chosen] >= .5 and gap >= threshold)
                if threshold is not None else None, raw_teacher_gap=gap, best_nonbest_logit_margin=margin,
                raw_top_two_logit_margin=ordered[0] - ordered[1])


@torch.no_grad()
def replay(head, rows, features, indices):
    """Replay actual single-board pointer logits and probabilities in FP32."""
    head.eval()
    _require(next(head.parameters()).dtype == torch.float32, "Reported deployment arithmetic must be FP32")
    output = []
    for start in range(0, len(indices), 128):
        batch = indices[start:start + 128]
        parts = [head(*features[i]) for i in batch]
        records = torch.cat([torch.cat((logits, logits.softmax(-1))) for logits in parts]).cpu().tolist()
        cursor = 0
        for index in batch:
            n = len(rows[index]["valid_moves"])
            output.append(_record(index, rows[index], records[cursor:cursor + n], records[cursor + n:cursor + 2 * n]))
            cursor += 2 * n
    return output


def aggregate(records, groups, fitted):
    indexed = {record["index"]: record for record in records}
    result = {}
    for name, indices in groups.items():
        chosen = [indexed[i] for i in indices]
        margins = [item["best_nonbest_logit_margin"] for item in chosen if item["best_nonbest_logit_margin"] is not None]
        scope = sum(i in fitted for i in indices)
        result[name] = dict(rows=len(chosen), best_hits=sum(item["best_hit"] for item in chosen),
                            mean_teacher_loss=mean(item["teacher_loss"] for item in chosen),
                            mean_normalized_cost=mean(item["normalized_cost"] for item in chosen),
                            strict_errors=sum(item["strict_error"] is True for item in chosen),
                            strict_eligible_rows=sum(item["strict_error"] is not None for item in chosen),
                            min_best_nonbest_logit_margin=min(margins, default=None),
                            mean_best_nonbest_logit_margin=mean(margins) if margins else None,
                            mean_raw_top_two_logit_margin=mean(item["raw_top_two_logit_margin"] for item in chosen),
                            used_for_fit=bool(scope), fit_rows=scope)
    return result


def _success(metrics, cohort):
    names = ("fit_hard",) if cohort == "hard_only" else ("fit_hard", "fit_easy")
    return all(metrics[n]["best_hits"] >= math.ceil(TARGET * metrics[n]["rows"]) for n in names)


def _observe(head, rows, features, groups, indices, cohort):
    fitted = set(indices)
    focus = {k: v for k, v in groups.items() if k in {"fit_hard", "fit_easy"} and fitted.issuperset(v)}
    summary = aggregate(replay(head, rows, features, indices), focus, fitted)
    return dict(succeeded=_success(summary, cohort), groups=summary)


def _svd(matrix):
    u, s, vt = torch.linalg.svd(matrix, full_matrices=False)
    high, low = float(s[0]), float(s[-1])
    cutoff = max(matrix.shape) * torch.finfo(matrix.dtype).eps * high
    rank = int((s > cutoff).sum())
    details = dict(rows=matrix.shape[0], columns=matrix.shape[1], rank=rank, full_row_rank=rank == matrix.shape[0],
                   sigma_min=low, sigma_max=high, cutoff=cutoff, condition=high / low if low > 0 else None)
    return (u, s, vt), details


def _min_solution(decomposition, residual):
    u, s, vt = decomposition
    return vt.T @ ((u.T @ residual) / (s[:, None] if residual.ndim == 2 else s))


@torch.no_grad()
def certificate(source, rows, features, target=1.0):
    """Minimum projected-query corrections, then minimum Q change for those corrections."""
    head = _head(source, dtype=torch.float64)
    features = _feature_view(features, "cpu", torch.float64)
    q = torch.stack([pair[0] for pair in features])
    augmented = torch.cat((q, torch.ones((len(rows), 1), dtype=q.dtype)), dim=1)
    x_svd, x_info = _svd(augmented)
    base_query = head.q(q)
    differences, projected_corrections, target_diffs, option_info = [], [], [], []
    for i, (row, (_, options)) in enumerate(zip(rows, features, strict=True)):
        projected = head.k(options)
        matrix = (projected[1:] - projected[:1]) * head.scale
        d_svd, info = _svd(matrix)
        option_info.append(info)
        target_logits = q.new_tensor([target if action in row["best_actions"] else 0. for action in row["valid_moves"]])
        desired = target_logits[1:] - target_logits[:1]
        differences.append(matrix)
        target_diffs.append(desired)
        if info["full_row_rank"]:
            projected_corrections.append(_min_solution(d_svd, desired - matrix @ base_query[i]))
    proof = dict(query=x_info, options=option_info, option_full_rank_count=len(projected_corrections),
                 target_best_nonbest_logit_margin=target)
    if not x_info["full_row_rank"] or len(projected_corrections) != len(rows):
        return source, dict(status="rank_deficient", **proof)
    projection = torch.stack(projected_corrections)
    delta = _min_solution(x_svd, projection)
    q_before = torch.cat((head.q.weight, head.q.bias[:, None]), dim=1)
    q_after = q_before + delta.T
    head.q.weight.copy_(q_after[:, :-1])
    head.q.bias.copy_(q_after[:, -1])
    actual = head.q(q)
    residual = max(float((mat @ vector - desired).abs().max()) for mat, vector, desired in
                   zip(differences, actual, target_diffs, strict=True))
    original_norm = math.sqrt(sum(float(t.double().square().sum()) for t in source.values()))
    result = {k: tensor.detach().float().cpu().clone() for k, tensor in head.state_dict().items()}
    k_bitwise = all(torch.equal(source[k], result[k]) for k in ("k.weight", "k.bias"))
    fp32_delta = math.sqrt(sum(float((value.double() - source[k].double()).square().sum()) for k, value in result.items()))
    _require(k_bitwise and all(torch.isfinite(value).all() for value in result.values()), "Certificate changed K or overflowed")
    return result, dict(status="solved", **proof, k_bitwise_unchanged=k_bitwise,
                        projected_residual_max_abs=float((augmented @ delta - projection).abs().max()),
                        logit_difference_residual_max_abs=residual, source_parameter_norm=original_norm,
                        fp64_q_delta_norm=float(delta.norm()), fp32_parameter_delta_norm=fp32_delta,
                        fp32_delta_to_source_norm=fp32_delta / original_norm if original_norm else None)


def _file_map(folder):
    return {path.relative_to(folder).as_posix(): digest(path) for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name != "run.lock" and path.suffix != ".tmp"
            and path != folder / "result.json"}


def _checked(folder, run_id):
    report = improve.read_json(folder / "result.json")
    if report is None:
        return None
    stamped = {key: value for key, value in report.items() if key != "result_identity"}
    _require(report["status"] == "completed" and report["identity"] == run_id
             and report["result_identity"] == identity(stamped), f"Report identity changed at {folder}")
    for name, checksum in report["files"].items():
        path = (folder / name).resolve()
        _require(path.is_relative_to(folder.resolve()) and path.is_file() and digest(path) == checksum,
                 f"Completed fit artifact changed: {path}")
    return report


def _seal(folder, run_id, **report):
    document = dict(status="completed", identity=run_id, files=_file_map(folder), **report)
    document["result_identity"] = identity(document)
    improve.lock_json(folder / "result.json", document)
    return document


def _trial_id(binding, seed, cohort, method):
    return identity(dict(binding=binding["identity"], source=binding["source_e50"][str(seed)],
                         seed=seed, cohort=cohort, method=method))


def _finish(folder, run_id, weights, data, indices, cohort, method, metadata):
    rows, features, groups = data
    checkpoint = folder / "head.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(dict(identity=run_id, diagnostic_only=True,
                    head_state={k: v.detach().cpu().float() for k, v in weights.items()}), temporary)
    temporary.replace(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = features[0][0].device
    records = replay(_head(saved["head_state"], device), rows, features, groups["all_training"])
    fitted = set(indices)
    metrics = aggregate(records, groups, fitted)
    if method == "source":
        hits, ce, cost = SOURCE_METRICS[metadata["seed"]]
        whole = metrics["all_training"]
        _require(whole["best_hits"] == hits and abs(whole["mean_teacher_loss"] - ce) < 1e-6
                 and abs(whole["mean_normalized_cost"] - cost) < 1e-6,
                 f"Source replay disagrees with R17 epoch50: {whole}")
    elif method == "certificate":
        fit = [r for r in records if r["index"] in fitted]
        margins = [r["best_nonbest_logit_margin"] for r in fit if r["best_nonbest_logit_margin"] is not None]
        accepted = metadata["proof"]["status"] == "solved" and all(r["best_hit"] for r in fit) and all(m >= .5 for m in margins)
        metadata["terminal"] = dict(succeeded=accepted, fit_rows=len(fit), best_hits=sum(r["best_hit"] for r in fit),
                                    min_best_nonbest_logit_margin=min(margins, default=None),
                                    all_best_rows=len(fit) - len(margins))
    else:
        _require(metadata["terminal"]["succeeded"] == _success(metrics, cohort),
                 "Reloaded official FP32 terminal prediction changed optimizer success")
    _atomic_jsonl(folder / "predictions.jsonl", records)
    return _seal(folder, run_id, cohort=cohort, method=method, diagnostic_only=True, replay_dtype="float32",
                 replay_device=device.type, head_parameter_sha256=round10_fit._state_hash(saved["head_state"]),
                 metrics=metrics, fit_indices=indices, fitted_rows=len(fitted), final_test_seeds_used=0, **metadata)


def _optimizer(folder, run_id, source, data, indices, cohort, method, plan, events, seed):
    folder.mkdir(parents=True, exist_ok=True)
    existing = _checked(folder, run_id)
    if existing is not None:
        return existing
    rows, features, groups = data
    device = features[0][0].device
    adam = method in ADAM
    dtype = torch.float32 if adam else torch.float64
    head = _head(source, device, dtype)
    batch = FullBatch(_choose(rows, indices), _feature_view(_choose(features, indices), device, dtype))
    if adam:
        optimizer = torch.optim.AdamW(head.parameters(), **plan["adam_methods"][method],
                                      weight_decay=plan["weight_decay"])
        limit = plan["adam_updates"]
    else:
        spec = plan["lbfgs"]
        optimizer = torch.optim.LBFGS(head.parameters(), lr=spec["lr"], history_size=spec["history_size"],
                                      max_iter=spec["max_iter_per_step"], max_eval=spec["max_eval_per_step"],
                                      line_search_fn=spec["line_search_fn"], tolerance_grad=spec["tolerance_grad"],
                                      tolerance_change=spec["tolerance_change"])
        eval_head = _head(source, device)
        limit = spec["max_outer_steps"]
    state = experiment.load_fit_state(folder, run_id)
    step, calls, changes, first, history = 0, 0, 0, None, []
    if state is not None:
        step, calls, changes = state["step"], state["closure_calls"], state["accepted_parameter_changes"]
        first, history = state["first_target"], state["history"]
        _require(state["method"] == method and 0 < step <= limit and history[-1]["step"] == step,
                 "Unexpected optimizer resume boundary")
        head.load_state_dict(state["head_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if adam:
            _require(calls == 0 and step % plan["adam_checkpoint_every"] == 0
                     and len(history) == step // plan["adam_check_every"]
                     and all(int(s["step"]) == step for s in optimizer.state.values()),
                     "Adam optimizer and history do not agree with checkpoint boundary")
        else:
            _require(len(history) == step and history[-1]["closure_calls"] == calls >= step
                     and int(optimizer.state[next(head.parameters())]["func_evals"]) == calls,
                     "L-BFGS optimizer and history do not agree with checkpoint boundary")

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        loss = batch(head)
        loss.backward()
        calls += 1
        return loss

    events.emit("optimizer", seed=seed, cohort=cohort, method=method, resumed_step=step)
    while step < limit and (adam or calls < spec["target_closure_calls"]):
        step += 1
        head.train()
        if adam:
            optimizer.zero_grad(set_to_none=True)
            batch(head).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), plan["adam_grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            check = step % plan["adam_check_every"] == 0
            checkpoint = step % plan["adam_checkpoint_every"] == 0
            eval_head = head
        else:
            previous_calls = calls
            before = [value.detach().clone() for value in head.parameters()]
            optimizer.step(closure)
            _require(int(optimizer.state[next(head.parameters())]["func_evals"]) == calls and calls > previous_calls,
                     "L-BFGS closure count does not agree with accepted-step boundary")
            changes += int(any(not torch.equal(a, b) for a, b in zip(before, head.parameters(), strict=True)))
            eval_head.load_state_dict(head.state_dict())
            check = True
            checkpoint = calls // 50 > previous_calls // 50 or calls >= spec["target_closure_calls"] or step == limit
        if check:
            observed = dict(step=step, closure_calls=calls, **_observe(eval_head, rows, features, groups, indices, cohort))
            history.append(observed)
            if first is None and observed["succeeded"]:
                first = observed
        if checkpoint:
            experiment.save_fit_state(folder, dict(step=step, method=method, closure_calls=calls,
                                                   accepted_parameter_changes=changes, history=history,
                                                   first_target=first, head_state=head.state_dict(),
                                                   optimizer_state=optimizer.state_dict()), run_id)
            events.emit("optimizer-checkpoint", seed=seed, cohort=cohort, method=method, step=step,
                        closure_calls=calls, target=history[-1]["succeeded"])
    with torch.no_grad():
        final_objective = float(batch(head))
    _require(math.isfinite(final_objective) and history[-1]["step"] == step, "Terminal optimizer observation missing")
    terminal = dict(history[-1], objective=final_objective)
    if not adam:
        target = spec["target_closure_calls"]
        terminal.update(closure_target=target, closure_overshoot=max(0, calls - target),
                        stop="closure_target" if calls >= target else "outer_step_cap",
                        accepted_parameter_changes=changes)
    return _finish(folder, run_id, head.state_dict(), data, indices, cohort, method,
                   dict(seed=seed, first_target=first, terminal=terminal, history=history, optimizer_dtype=str(dtype),
                        optimizer_device=device.type, source_parameter_sha256=round10_fit._state_hash(source)))


def run(out, plan_only=False):
    """Run or verify the locked fit diagnostics, using a dedicated output directory."""
    out = Path(out).resolve()
    target = out / "fit"
    target.mkdir(exist_ok=True)
    with RunLock(target):
        binding, plan, split = _bound(out, target)
        completed = _checked(target, binding["identity"])
        if completed is not None:
            return completed
        if plan_only:
            return binding
        from . import native
        _require(torch.cuda.is_available(), "Round18 Adam diagnostics require native CUDA")
        native.configure(SimpleNamespace(device="cuda", threads=2))
        events = experiment.Events(target)
        rows, features, groups = _training_only(binding, split, plan)
        cpu_data = rows, features, groups
        gpu_data = rows, _feature_view(features, "cuda"), groups
        sources, trials = {}, {}
        for seed in SEEDS:
            key = str(seed)
            base = target / f"seed-{seed}"
            source_dir = base / "source"
            source_dir.mkdir(parents=True, exist_ok=True)
            source = _source_weights(binding, seed)
            run_id = _trial_id(binding, seed, "none", "source")
            sources[key] = _checked(source_dir, run_id) or _finish(
                source_dir, run_id, source, gpu_data, [], "none", "source", dict(seed=seed))
            arms = {name: {} for name in CERTIFICATES}
            for cohort in COHORTS:
                indices = plan["cohorts"][cohort]
                for method in ADAM:
                    arms[cohort][method] = _optimizer(
                        base / cohort / method, _trial_id(binding, seed, cohort, method), source, gpu_data,
                        indices, cohort, method, plan, events, seed)
                if arms[cohort]["adam_high"]["terminal"]["succeeded"]:
                    arms[cohort]["lbfgs"] = dict(status="skipped", reason="adam_high_terminal_succeeded")
                else:
                    arms[cohort]["lbfgs"] = _optimizer(
                        base / cohort / "lbfgs", _trial_id(binding, seed, cohort, "lbfgs"), source, cpu_data,
                        indices, cohort, "lbfgs", plan, events, seed)
            for cohort in CERTIFICATES:
                method = "certificate"
                indices = groups["all_max64"] if cohort == "full_max64" else plan["cohorts"][cohort]
                folder = base / cohort / method
                folder.mkdir(parents=True, exist_ok=True)
                run_id = _trial_id(binding, seed, cohort, method)
                report = _checked(folder, run_id)
                if report is None:
                    events.emit("certificate", seed=seed, cohort=cohort)
                    weights, proof = certificate(source, _choose(rows, indices), _choose(features, indices),
                                                 plan["certificate"]["target_best_nonbest_logit_margin"])
                    report = _finish(folder, run_id, weights, cpu_data, indices, cohort, method,
                                     dict(seed=seed, proof=proof, source_parameter_sha256=round10_fit._state_hash(source)))
                arms[cohort][method] = report
            trials[key] = arms
        _bound(out, target)
        events.emit("fit", status="completed", train_rows=len(rows), final_test_seeds_used=0)
        return _seal(target, binding["identity"], sources=sources, trials=trials, train_rows=len(rows),
                     new_encoder_rows=0, development_rows_used_for_fit=0, development_rows_evaluated=0,
                     final_test_seeds_used=0, fresh_games=0, diagnostic_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    run(args.out, args.plan_only)


if __name__ == "__main__":
    main()

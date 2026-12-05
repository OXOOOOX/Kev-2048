"""Conditional LoRA experiment with a matched, live-encoder head-only control."""

from collections import Counter
from dataclasses import replace
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time
import uuid

import torch
from torch.nn import functional as F

from . import device as device_mod
from .assets import FILES, ORIGINAL_DIGESTS
from .data import digest, write
from .experiment import assert_prediction_parity, stratified_indices
from .preparation import identity, runtime_identity


SEED = 96729100
ACCUMULATION = 16
PILOT_STEPS = 32
CONTROL_TIMING_STEPS = 4
HEAD_LR = 8e-5
ADAPTER_LR = 1e-5
KL_WEIGHT = 0.15
STAGES = ("early", "middle", "late")
PATHS = ("head.pt", *FILES)
ARMS = ("lora", "lora-head-control")


class DeadlineReached(RuntimeError):
    pass


def _check_deadline(deadline):
    if time.time() >= deadline:
        raise DeadlineReached("LoRA computation budget reached at a resumable boundary")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hashes(folder, names=PATHS):
    return {name: digest(folder / name) for name in names}


def _check_files(folder, hashes):
    if _hashes(folder, hashes) != hashes:
        raise ValueError("LoRA experiment evidence changed: " + str(folder))


def _scratch(folder, name):
    path = folder / (f".{name}-" + uuid.uuid4().hex)
    path.mkdir()
    return path


def _free_cuda():
    device_mod.free_memory()


def _order(count, epoch):
    order = list(range(count))
    random.Random(SEED + epoch).shuffle(order)
    return order


def _weights(rows, recipe):
    if recipe.stage_weights is None:
        return [1.0] * len(rows)
    counts = Counter(row["stage"] for row in rows)
    if set(counts) != set(STAGES):
        raise ValueError("Stage-weighted LoRA requires all three stages")
    weights = {stage: weight * len(rows) / counts[stage]
               for stage, weight in zip(STAGES, recipe.stage_weights, strict=True)}
    return [weights[row["stage"]] for row in rows]


def _native_probabilities(tok, model, rows, deadline):
    from .native import record

    predictions = []
    with torch.no_grad():
        for row in rows:
            _check_deadline(deadline)
            probabilities, = model.probs(record(tok, model, row))
            values = probabilities.detach().float().cpu().tolist()
            options = row["valid_moves"]
            if (len(values) != len(options) or not all(math.isfinite(p) and 0 <= p <= 1 for p in values)
                    or not math.isclose(sum(values), 1.0, abs_tol=1e-5)):
                raise ValueError("LoRA native inference returned invalid legal probabilities")
            action = options[max(range(len(values)), key=values.__getitem__)]
            predictions.append(dict(predicted=action, probabilities=values))
    return predictions


def _merged_predictions(base, checkpoint, rows, deadline):
    from .native import local_model

    _check_deadline(deadline)
    tok, model, _ = local_model(base, checkpoint, "cuda")
    try:
        return _native_probabilities(tok, model, rows, deadline)
    finally:
        del model
        _free_cuda()


def _metrics(rows, predictions, recipe, reference):
    from .improve_fit import action_costs

    teacher = objective = total = 0.0
    hits = 0
    for row, pred, initial, weight in zip(rows, predictions, reference, _weights(rows, recipe), strict=True):
        probs = pred["probabilities"]
        best_mass = sum(p for a, p in zip(row["valid_moves"], probs, strict=True) if a in row["best_actions"])
        imitation = -math.log(max(1e-30, min(1.0, best_mass)))
        expected_cost = sum(p * c for p, c in zip(probs, action_costs(row), strict=True))
        kl = sum(q * (math.log(q) - math.log(max(1e-30, p)))
                 for q, p in zip(initial["probabilities"], probs, strict=True) if q > 0)
        teacher += imitation
        objective += weight * (imitation + recipe.action_cost_weight * expected_cost)
        total += weight * (imitation + recipe.action_cost_weight * expected_cost + KL_WEIGHT * kl)
        hits += pred["predicted"] in row["best_actions"]
    count = len(rows)
    return dict(n=count, teacher_loss=teacher / count, objective=objective / count,
                total_loss=total / count, best_rate=hits / count, best_hits=hits)


def _adapter_state(model):
    from peft import get_peft_model_state_dict

    return {name: tensor.detach().cpu().clone()
            for name, tensor in get_peft_model_state_dict(model.lm).items()}


def _head_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.head.state_dict().items()}


def _same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def _adapter_parameter(name):
    return ".lora_A." in name or ".lora_B." in name


def _base_digest(model):
    """Hash the actual in-memory frozen base parameters before the deliberate serving merge."""
    result = hashlib.sha256()
    for name, tensor in model.lm.named_parameters():
        if _adapter_parameter(name):
            continue
        if tensor.requires_grad or tensor.grad is not None:
            raise ValueError("A frozen base parameter acquired gradients: " + name)
        result.update((name + str(tensor.dtype) + str(tuple(tensor.shape))).encode("utf-8"))
        for part in tensor.detach().reshape(-1).split(2 ** 20):
            result.update(memoryview(part.to("cpu").contiguous().view(torch.uint8).numpy()))
    return result.hexdigest()


def _unmerged(base, checkpoint, device="cuda", *, gradient_checkpointing: bool = True):
    from kev.checkpoint import Checkpoint, LoadOptions
    from safetensors.torch import load_file

    device = device_mod.require_available(device)
    ck = Checkpoint(str(checkpoint))
    meta = copy.copy(ck.meta)
    if (meta.weights, meta.weights_dtype, meta.head_dim, meta.lora, meta.special_embeddings) != (
            "lora", "fp32", 256, 16, False):
        raise ValueError("Expected the pinned FP32 Kev-0.8B rank-16 architecture")
    ck.meta.base = str(base)
    ck.meta.base_revision = None
    tok, model = ck.load(device, LoadOptions(dtype=torch.float32, merge=False, temperature=1.0))
    model.requires_grad_(False)
    if not _same_state(_adapter_state(model), load_file(checkpoint / "adapter_model.safetensors")):
        raise ValueError("Trainable adapter does not exactly match its warm-start file")
    if not _same_state(_head_state(model), meta.head):
        raise ValueError("Trainable pointer does not exactly match its warm start")
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Training weights must remain FP32 under autocast")
    model.lm.config.use_cache = False
    if gradient_checkpointing:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not model.lm.is_gradient_checkpointing:
            raise ValueError("Kev backbone did not enable gradient checkpointing")
    else:
        model.lm.gradient_checkpointing_disable()
    return tok, model, meta


def _optimizer(model, train_adapter):
    model.requires_grad_(False)
    adapter = [p for name, p in model.lm.named_parameters() if _adapter_parameter(name)]
    head = list(model.head.parameters())
    if not adapter or not head:
        raise ValueError("Missing adapter or pointer parameters")
    for parameter in head:
        parameter.requires_grad_(True)
    groups = [dict(params=head, lr=HEAD_LR)]
    if train_adapter:
        for parameter in adapter:
            parameter.requires_grad_(True)
        groups.append(dict(params=adapter, lr=ADAPTER_LR))
    return torch.optim.AdamW(groups, weight_decay=0.02), head, adapter if train_adapter else []


def _group_norm(parameters):
    norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def _fit_steps(tok, model, rows, reference, order, recipe, train_adapter, epoch, events, label, deadline,
               previous_optimizer=None):
    from .improve_fit import action_costs
    from .native import record

    weights = _weights(rows, recipe)
    optimizer, heads, adapters = _optimizer(model, train_adapter)
    if previous_optimizer is not None:
        optimizer.load_state_dict(torch.load(previous_optimizer, map_location="cpu", weights_only=True))
    model.train()
    torch.manual_seed(SEED + epoch)
    torch.cuda.synchronize()
    started = time.perf_counter()
    steps = math.ceil(len(order) / ACCUMULATION)
    norm_peak = head_norm = adapter_norm = 0.0
    running_loss = torch.zeros((), device="cuda")
    for step, offset in enumerate(range(0, len(order), ACCUMULATION), start=1):
        group = order[offset:offset + ACCUMULATION]
        optimizer.zero_grad(set_to_none=True)
        for index in group:
            _check_deadline(deadline)
            row = rows[index]
            encoded = record(tok, model, row)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (logits,), = model.forward_batch([encoded], shared_prefix=False)
            logp = logits.float().log_softmax(-1)
            if logp.shape != (len(row["valid_moves"]),):
                raise ValueError("Training logits do not match the legal action order")
            best = torch.tensor([a in row["best_actions"] for a in row["valid_moves"]], device=logp.device)
            costs = torch.tensor(action_costs(row), device=logp.device, dtype=logp.dtype)
            target = torch.tensor(reference[index]["probabilities"], device=logp.device, dtype=logp.dtype)
            imitation = (-torch.logsumexp(logp.masked_fill(~best, -torch.inf), dim=0)).clamp_min(0)
            kl = F.kl_div(logp, target, reduction="sum")
            loss = weights[index] * (imitation + recipe.action_cost_weight * (logp.exp() * costs).sum()
                                     + KL_WEIGHT * kl)
            (loss / len(group)).backward()
            running_loss += loss.detach()
        if step == 1 or head_norm == 0 or (train_adapter and adapter_norm == 0):
            head_norm = max(head_norm, _group_norm(heads))
            adapter_norm = max(adapter_norm, _group_norm(adapters))
        norm = torch.nn.utils.clip_grad_norm_(heads + adapters, 1.0, error_if_nonfinite=True)
        norm_peak = max(norm_peak, float(norm))
        optimizer.step()
        if step % 10 == 0 or step == steps:
            events.emit("lora_fit", trial=label, epoch=epoch, optimizer_step=step, steps=steps,
                        mean_training_loss=float(running_loss) / min(step * ACCUMULATION, len(order)))
    torch.cuda.synchronize()
    if head_norm <= 0 or (train_adapter and adapter_norm <= 0):
        raise ValueError("LoRA pilot/fit did not produce gradients in every trainable group")
    return optimizer, dict(steps=steps, train_rows_seen=len(order), seconds=time.perf_counter() - started,
                           peak_total_grad_norm=norm_peak, observed_head_grad_norm=head_norm,
                           observed_adapter_grad_norm=adapter_norm)


def _checkpoint(folder, model, meta, initial, state, trial_identity, label, epoch):
    from kev.checkpoint import write_meta
    from safetensors.torch import load_file, save_file

    folder.mkdir()
    for name in FILES:
        if name != "adapter_model.safetensors" or label == "lora-head-control":
            shutil.copyfile(initial / name, folder / name)
    if label != "lora-head-control":
        save_file(state, folder / "adapter_model.safetensors", metadata={"format": "pt"})
    if not _same_state(state, load_file(folder / "adapter_model.safetensors")):
        raise ValueError("Saved LoRA state differs from in-memory adapter")
    saved = replace(meta, head=_head_state(model), temperature=1.0, extra={**meta.extra,
        "kev2048_improve": dict(identity=trial_identity, trial=label, epoch=epoch,
                                initial_head_sha256=digest(initial / "head.pt"))})
    write_meta(str(folder), saved)


def _probe_diagnostic(before, after):
    return dict(rows=len(before), max_abs_probability_error=max(
        abs(a - b) for left, right in zip(before, after, strict=True)
        for a, b in zip(left["probabilities"], right["probabilities"], strict=True)),
        argmax_disagreements=sum(a["predicted"] != b["predicted"] for a, b in zip(before, after, strict=True)))


def _fit_and_publish(base, initial, current, pending, train_rows, reference, order, dev_rows, recipe,
                     branch_identity, trial, epoch, events, deadline, previous_optimizer=None, pilot=False):
    _check_deadline(deadline)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    free_before, device_memory = torch.cuda.mem_get_info()
    tok, model, meta = _unmerged(base, current)
    try:
        base_before = _base_digest(model)
        old_head, old_adapter = _head_state(model), _adapter_state(model)
        train_adapter = trial != "lora-head-control"
        optimizer, timing = _fit_steps(tok, model, train_rows, reference, order, recipe, train_adapter,
                                       epoch, events, trial, deadline, previous_optimizer)
        peak_training = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        changed_head = not _same_state(old_head, _head_state(model))
        adapter = _adapter_state(model)
        changed_adapter = not _same_state(old_adapter, adapter)
        if not changed_head or changed_adapter != train_adapter:
            raise ValueError("LoRA/controlled training updated the wrong parameter groups")
        if not pilot:
            torch.save(optimizer.state_dict(), pending / "optimizer.pt")
        del optimizer

        control_timing = None
        if pilot:
            # Time the matched frozen-adapter path without changing the pilot checkpoint.
            pilot_head = model.head
            model.head = copy.deepcopy(pilot_head)
            control_optimizer, control_timing = _fit_steps(tok, model, train_rows, reference,
                order[:CONTROL_TIMING_STEPS * ACCUMULATION], recipe, False, epoch,
                events, "lora-control-timing", deadline)
            del control_optimizer
            model.head = pilot_head
            del pilot_head
        if _base_digest(model) != base_before:
            raise ValueError("Frozen base parameter bytes changed during LoRA training")
        model.eval().requires_grad_(False)
        model.lm.gradient_checkpointing_disable()
        probe = sorted(set(stratified_indices(dev_rows, 32) + stratified_indices(dev_rows, 128)))
        probe_rows = [dev_rows[i] for i in probe]
        unmerged = _native_probabilities(tok, model, probe_rows, deadline)
        _checkpoint(pending / "checkpoint", model, meta, initial, adapter, branch_identity, trial, epoch)
        model.lm = model.lm.merge_and_unload()
        eval_started = time.perf_counter()
        predictions = _native_probabilities(tok, model, dev_rows, deadline)
        eval_seconds = time.perf_counter() - eval_started
    finally:
        del model
        _free_cuda()

    expected = [predictions[i] for i in probe]
    reloaded = _merged_predictions(base, pending / "checkpoint", probe_rows, deadline)
    reload = assert_prediction_parity(expected, reloaded)
    write(pending / "dev-predictions.json", predictions)
    return dict(optimizer=timing, control_timing=control_timing, dev_seconds=eval_seconds,
                dev_rows=len(dev_rows), wall_seconds=time.perf_counter() - started,
                checkpoint_files=_hashes(pending / "checkpoint"), probe_indices=probe,
                native_reload=reload, unmerged_vs_merged=_probe_diagnostic(unmerged, expected),
                base_frozen_sha256=base_before, base_parameters_unchanged=True,
                head_updated=changed_head, adapter_updated=changed_adapter,
                peak_training_allocated_bytes=peak_training, peak_training_reserved_bytes=peak_reserved,
                cuda_memory_free_before_bytes=free_before, cuda_memory_total_bytes=device_memory)


def _checked_epoch(path, branch_identity, arm, epoch):
    result = _read(path / "result.json")
    if (result["identity"], result["id"], result["epoch"]) != (branch_identity, arm, epoch):
        raise ValueError("LoRA checkpoint/epoch identity is invalid")
    _check_files(path / "checkpoint", result["checkpoint_files"])
    _check_files(path, result["artifacts"])
    return result


def _pilot(base, initial, out, train, dev, recipe, branch_identity, events, deadline):
    path = out / "pilot"
    if path.exists():
        return _checked_epoch(path, branch_identity, "lora-pilot", 0)
    pending = _scratch(out, "pilot")
    order = _order(len(train), 1)[:PILOT_STEPS * ACCUMULATION]
    sample = [train[i] for i in order]
    started = time.perf_counter()
    policy = _merged_predictions(base, initial, sample, deadline)
    reference_seconds = time.perf_counter() - started
    write(pending / "initial-policy.json", dict(indices=order, predictions=policy))
    references = dict(zip(order, policy, strict=True))
    dev_indices = sorted(set(stratified_indices(dev, 32) + stratified_indices(dev, 128)))
    result = _fit_and_publish(base, initial, initial, pending, train, references, order,
        [dev[i] for i in dev_indices], recipe, branch_identity, "lora-pilot", 1, events, deadline, pilot=True)
    result.update(id="lora-pilot", epoch=0, identity=branch_identity, reference_seconds=reference_seconds,
                  reference_rows=len(sample), original_dev_indices=dev_indices,
                  artifacts=_hashes(pending, ("initial-policy.json", "dev-predictions.json")))
    write(pending / "result.json", result)
    pending.rename(path)
    return result


def _forecast(pilot, train_count, dev_count, remaining):
    """Include both arms, their native dev passes, setup/reload and warm-start probabilities."""
    train = pilot["optimizer"]
    control = pilot["control_timing"]
    updates = math.ceil(train_count / ACCUMULATION)
    trainer_seconds = updates * (train["seconds"] / train["steps"] + control["seconds"] / control["steps"])
    eval_row = pilot["dev_seconds"] / pilot["dev_rows"]
    overhead = max(0.0, pilot["wall_seconds"] - train["seconds"] - control["seconds"] - pilot["dev_seconds"])
    per_epoch = trainer_seconds + 2 * (dev_count * eval_row + overhead)
    reference = (train_count + dev_count - pilot["reference_rows"]) * (
        pilot["reference_seconds"] / pilot["reference_rows"])
    estimates = {str(epochs): 1.25 * (reference + epochs * per_epoch) for epochs in (1, 2)}
    epochs = next((n for n in (2, 1) if estimates[str(n)] <= remaining), 0)
    return dict(epochs=epochs, estimated_seconds=estimates, remaining_seconds=remaining, reserve_factor=1.25,
                baseline_seconds=reference, per_epoch_seconds_for_both_arms=per_epoch)


def _baseline(base, initial, out, train, dev, recipe, branch_identity, deadline):
    path = out / "baseline.json"
    if path.exists():
        stored = _read(path)
        checksum = stored.pop("sha256")
        if stored["identity"] != branch_identity or identity(stored) != checksum:
            raise ValueError("LoRA initialization policy changed")
        return stored
    sample = _read(out / "pilot" / "initial-policy.json")
    existing = dict(zip(sample["indices"], sample["predictions"], strict=True))
    missing = [i for i in range(len(train)) if i not in existing]
    additional = _merged_predictions(base, initial, [*(train[i] for i in missing), *dev], deadline)
    existing.update(zip(missing, additional[:len(missing)], strict=True))
    dev_ref = additional[len(missing):]
    released = dict(identity=branch_identity, train=[existing[i] for i in range(len(train))], dev=dev_ref,
                    dev_metrics=_metrics(dev, dev_ref, recipe, dev_ref))
    write(path, {**released, "sha256": identity(released)})
    return released


def _arm(base, initial, out, train, dev, recipe, branch_identity, epochs, baseline, arm, events, deadline):
    path = out / arm
    path.mkdir(exist_ok=True)
    history = [dict(epoch=0, dev_metrics=baseline["dev_metrics"], checkpoint=str(initial))]
    current = initial
    previous_optimizer = None
    for epoch in range(1, epochs + 1):
        epoch_path = path / f"epoch-{epoch:03d}"
        if epoch_path.exists():
            report = _checked_epoch(epoch_path, branch_identity, arm, epoch)
        else:
            pending = _scratch(path, epoch_path.name)
            report = _fit_and_publish(base, initial, current, pending, train, baseline["train"],
                _order(len(train), epoch), dev, recipe, branch_identity, arm, epoch, events, deadline,
                previous_optimizer=previous_optimizer)
            metric = _metrics(dev, _read(pending / "dev-predictions.json"), recipe, baseline["dev"])
            report.update(id=arm, identity=branch_identity, epoch=epoch, dev_metrics=metric,
                          artifacts=_hashes(pending, ("dev-predictions.json", "optimizer.pt")))
            write(pending / "result.json", report)
            pending.rename(epoch_path)
        current = epoch_path / "checkpoint"
        previous_optimizer = epoch_path / "optimizer.pt"
        history.append(dict(**report, checkpoint=str(current)))

    best = min(history, key=lambda row: (row["dev_metrics"]["objective"], row["epoch"]))
    checkpoint = Path(best["checkpoint"])
    predictions = checkpoint.parent / "dev-predictions.json" if best["epoch"] else out / "baseline-dev-predictions.json"
    if best["epoch"] == 0 and not predictions.exists():
        write(predictions, baseline["dev"])
    elif best["epoch"] == 0 and _read(predictions) != baseline["dev"]:
        raise ValueError("LoRA baseline prediction artifact changed")
    report_path = path / "result.json"
    result = dict(status="completed", id=arm, identity=branch_identity, best_epoch=best["epoch"],
                  baseline_fallback=best["epoch"] == 0, completed_epochs=epochs,
                  optimizer_steps=sum(item["optimizer"]["steps"] for item in history[1:]),
                  checkpoint=str(checkpoint), checkpoint_files=_hashes(checkpoint),
                  predictions=str(predictions), predictions_sha256=digest(predictions),
                  result_path=str(report_path), history=history,
                  artifact_sha256={f"epoch-{ep:03d}/result.json": digest(path / f"epoch-{ep:03d}" / "result.json")
                                   for ep in range(1, epochs + 1)})
    if not report_path.exists():
        write(report_path, result)
    elif _read(report_path) != result:
        raise ValueError("LoRA arm summary differs from its verified epochs")
    return result


def _verify_completed(out, result, branch_identity):
    if result["identity"] != branch_identity:
        raise ValueError("Saved LoRA result belongs to a different branch")
    if result["status"] not in ("completed", "skipped", "failed"):
        raise ValueError("Invalid terminal LoRA status")
    if "pilot" in result:
        if _checked_epoch(out / "pilot", branch_identity, "lora-pilot", 0) != result["pilot"]:
            raise ValueError("LoRA pilot evidence changed")
        if _read(out / "budget-decision.json") != result["budget_decision"]:
            raise ValueError("LoRA budget decision changed")
    if result["status"] == "completed":
        if tuple(trial["id"] for trial in result["trials"]) != ARMS:
            raise ValueError("Completed LoRA result must contain both matched arms")
        counts = {trial["optimizer_steps"] for trial in result["trials"]}
        if len(counts) != 1 or next(iter(counts)) <= 0:
            raise ValueError("Completed LoRA result has unequal optimization step counts")
    for trial in result["trials"]:
        arm, report = trial["id"], Path(trial["result_path"])
        if arm not in ARMS or report != out / arm / "result.json" or _read(report) != trial:
            raise ValueError("Completed LoRA arm report changed")
        _check_files(Path(trial["checkpoint"]), trial["checkpoint_files"])
        _check_files(out / arm, trial["artifact_sha256"])
        for epoch in range(1, trial["completed_epochs"] + 1):
            _checked_epoch(out / arm / f"epoch-{epoch:03d}", branch_identity, arm, epoch)
        if digest(trial["predictions"]) != trial["predictions_sha256"]:
            raise ValueError("Completed LoRA predictions changed")
    return result


def run(base: Path, initial_checkpoint: Path, out: Path, train_rows, dev_rows, recipe,
        run_identity: str, events, deadline: float, resume: bool = False, *,
        planning_deadline: float | None = None) -> dict:
    """Run only after the head gate; caller holds the preparation budget and run lock."""
    base, initial, out = Path(base).resolve(), Path(initial_checkpoint).resolve(), Path(out).resolve()
    if len(train_rows) != 2000 or len(dev_rows) != 2000:
        raise ValueError("LoRA expects the fixed 2,000 training and 2,000 dev boards")
    initial_files = _hashes(initial)
    if initial_files["adapter_model.safetensors"] != ORIGINAL_DIGESTS["adapter_model.safetensors"]:
        raise ValueError("LoRA must start from the original frozen adapter plus the selected head")
    resolved = dict(parent_identity=run_identity, initial=str(initial), base=str(base),
        initial_files=initial_files, train_sha256=identity(train_rows), dev_sha256=identity(dev_rows),
        stage_weights=None if recipe.stage_weights is None else list(recipe.stage_weights),
        action_cost_weight=recipe.action_cost_weight, runtime=runtime_identity(),
        cuda=torch.version.cuda, fp32_master=True, bf16_autocast=True, gradient_checkpointing=True,
        microbatch=1, accumulation=ACCUMULATION, pilot_steps=PILOT_STEPS, seed=SEED,
        optimizer=dict(head_lr=HEAD_LR, adapter_lr=ADAPTER_LR, weight_decay=0.02, clip=1.0, kl=KL_WEIGHT),
        implementation_sha256=digest(Path(__file__)))
    branch_identity = identity(resolved)
    resolved["identity"] = branch_identity
    if not out.exists():
        out.mkdir(parents=True)
        write(out / "resolved-config.json", resolved)
    elif not resume or _read(out / "resolved-config.json") != resolved:
        raise ValueError("LoRA branch already exists or its identity changed")
    target = out / "result.json"
    if target.exists():
        return _verify_completed(out, _read(target), branch_identity)

    trials = []
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            result = dict(status="skipped", reason="Native CUDA BF16 is unavailable")
        else:
            events.emit("lora_pilot", status="running", optimizer_steps=PILOT_STEPS)
            pilot = _pilot(base, initial, out, train_rows, dev_rows, recipe, branch_identity, events, deadline)
            decision_path = out / "budget-decision.json"
            if decision_path.exists():
                decision = _read(decision_path)
                if (decision["identity"] != branch_identity
                        or decision["pilot_sha256"] != digest(out / "pilot" / "result.json")):
                    raise ValueError("LoRA timing decision changed")
            else:
                forecast_deadline = deadline if planning_deadline is None else min(deadline, planning_deadline)
                decision = _forecast(pilot, len(train_rows), len(dev_rows), max(0.0, forecast_deadline - time.time()))
                decision.update(identity=branch_identity, pilot_sha256=digest(out / "pilot" / "result.json"))
                write(decision_path, decision)
            events.emit("lora_budget_decision", epochs=decision["epochs"],
                        estimated_seconds=decision["estimated_seconds"], remaining_seconds=decision["remaining_seconds"])
            if not decision["epochs"]:
                result = dict(status="skipped", reason="Measured time with 25% margin cannot fit one matched epoch",
                              pilot=pilot, budget_decision=decision)
            else:
                baseline = _baseline(base, initial, out, train_rows, dev_rows, recipe, branch_identity, deadline)
                for arm in ARMS:
                    trials.append(_arm(base, initial, out, train_rows, dev_rows, recipe, branch_identity,
                                       decision["epochs"], baseline, arm, events, deadline))
                if len({trial["optimizer_steps"] for trial in trials}) != 1:
                    raise ValueError("LoRA and head-control optimization step counts differ")
                result = dict(status="completed", pilot=pilot, budget_decision=decision)
    except DeadlineReached as error:
        return dict(status="budget_stopped", identity=branch_identity, reason=str(error), trials=trials)
    except (RuntimeError, ValueError) as error:
        events.emit("lora_failed", status="failed", error_type=type(error).__name__, message=str(error))
        result = dict(status="failed", reason=str(error), error_type=type(error).__name__)
    finally:
        _free_cuda()
    _check_files(initial, initial_files)
    result.update(identity=branch_identity, trials=trials)
    write(target, result)
    return result

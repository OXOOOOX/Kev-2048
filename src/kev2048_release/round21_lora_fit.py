"""Matched FP32 LoRA/head training primitives; no KL or action-cost loss."""

from copy import deepcopy
import random
import time

import torch

from . import improve_lora, native


def order(count, seed, epoch):
    result = list(range(count))
    random.Random(seed + epoch).shuffle(result)
    return result


def teacher_loss(logits, row):
    if logits.shape != (len(row["valid_moves"]),):
        raise ValueError("Logits do not match the legal action order")
    labels = [a in row["best_actions"] for a in row["valid_moves"]]
    if not any(labels):
        raise ValueError("Teacher best set is empty")
    if all(labels):
        return logits.float().sum() * 0
    best = torch.tensor(labels, device=logits.device)
    logp = logits.float().log_softmax(-1)
    return (-torch.logsumexp(logp.masked_fill(~best, -torch.inf), dim=0)).clamp_min(0)


def no_dropout(model):
    # Keep the backbone in training mode for gradient checkpointing. Both arms
    # explicitly use deterministic features, including the frozen cached arm.
    model.train()
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
            count += 1
    return count


def optimizer(model, train_adapter, head_lr=2e-5, adapter_lr=1e-5):
    model.requires_grad_(False)
    heads = list(model.head.parameters())
    adapters = [p for name, p in model.lm.named_parameters() if improve_lora._adapter_parameter(name)]
    for p in heads:
        p.requires_grad_(True)
    groups = [dict(params=heads, lr=head_lr)]
    if train_adapter:
        for p in adapters:
            p.requires_grad_(True)
        groups.append(dict(params=adapters, lr=adapter_lr))
    opt = torch.optim.AdamW(groups, weight_decay=.02)
    return opt, heads, adapters if train_adapter else []


@torch.no_grad()
def encoded_features(model, encoded):
    from kev.model import rows_of

    layouts, locations = [], []
    for enc in encoded:
        state, positions, questions = rows_of(enc)
        if len(questions) != 1:
            raise ValueError("This experiment requires exactly one question per board")
        q = questions[0]
        layouts.append((state + q["ids"], positions + q["pos"]))
        locations.append((len(state) + q["decide"], [len(state) + p for p in q["opts"]]))
    hidden = model._rows_hidden(layouts)
    return [(h[d].detach().clone(), h[k].detach().clone())
            for h, (d, k) in zip(hidden, locations, strict=True)]


def cached_logits(head, features):
    return [head(q, k) for q, k in features]


def live_logits(model, encoded):
    return [one[0] for one in model.forward_batch(encoded, shared_prefix=False)]


def update(model, opt, rows, encoded, group, microbatch, heads, adapters, features=None):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, len(group), microbatch):
        indices = group[start:start + microbatch]
        logits = (live_logits(model, [encoded[i] for i in indices]) if features is None
                  else cached_logits(model.head, [features[i] for i in indices]))
        losses = torch.stack([teacher_loss(z, rows[i]) for i, z in zip(indices, logits, strict=True)])
        if not bool(torch.isfinite(losses).all()):
            raise ValueError("Nonfinite teacher loss")
        (losses.sum() / len(group)).backward()
        total += float(losses.detach().sum())
    head_grad = improve_lora._group_norm(heads)
    adapter_grad = improve_lora._group_norm(adapters)
    if head_grad <= 0 or (adapters and adapter_grad <= 0):
        raise ValueError("A declared training group has no gradient")
    norm = torch.nn.utils.clip_grad_norm_(heads + adapters, 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(loss_sum=total, rows=len(group), head_grad=head_grad, adapter_grad=adapter_grad,
                grad_norm=float(norm))


@torch.no_grad()
def predict(model, encoded, rows, microbatch, features=None):
    result = []
    for start in range(0, len(rows), microbatch):
        chunk = rows[start:start + microbatch]
        logits = (live_logits(model, encoded[start:start + microbatch]) if features is None
                  else cached_logits(model.head, features[start:start + microbatch]))
        for row, z in zip(chunk, logits, strict=True):
            p = z.float().softmax(-1).cpu().tolist()
            if len(p) != len(row["valid_moves"]) or not all(0 <= x <= 1 for x in p):
                raise ValueError("Invalid policy probabilities")
            result.append(dict(predicted=row["valid_moves"][max(range(len(p)), key=p.__getitem__)],
                               probabilities=p))
    return result


def metrics(rows, predictions):
    import math
    values = []
    for row, pred in zip(rows, predictions, strict=True):
        vals = row["action_values"]
        high, low = max(vals.values()), min(vals.values())
        mass = sum(p for a, p in zip(row["valid_moves"], pred["probabilities"], strict=True)
                   if a in row["best_actions"])
        values.append(dict(hit=pred["predicted"] in row["best_actions"], loss=-math.log(max(mass, 1e-30)),
                           cost=(high - vals[pred["predicted"]]) / (high - low) if high > low else 0))
    n = len(values)
    return dict(n=n, best_hits=sum(v["hit"] for v in values),
                best_rate=sum(v["hit"] for v in values) / n,
                teacher_loss=sum(v["loss"] for v in values) / n,
                mean_cost=sum(v["cost"] for v in values) / n)


def restore(model, state):
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model.lm, state["adapter"])
    model.head.load_state_dict(state["head"])


def snapshot(model):
    return dict(head=improve_lora._head_state(model), adapter=improve_lora._adapter_state(model))


def benchmark(model, rows, encoded, indices, out, events):
    """Disposable steps; restore the exact common weights before each candidate."""
    from .data import write

    initial = snapshot(model)
    samples = []
    for micro in (4, 8, 16):
        restore(model, initial)
        no_dropout(model)
        opt, heads, adapters = optimizer(model, True)
        torch.cuda.reset_peak_memory_stats()
        try:
            update(model, opt, rows, encoded, indices, micro, heads, adapters)
            torch.cuda.synchronize()
            started = time.monotonic()
            for _ in range(2):
                stats = update(model, opt, rows, encoded, indices, micro, heads, adapters)
            torch.cuda.synchronize()
            sample = dict(microbatch=micro, seconds_per_step=(time.monotonic() - started) / 2,
                          peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_reserved=torch.cuda.max_memory_reserved(), stats=stats, status="ok")
        except torch.OutOfMemoryError:
            sample = dict(microbatch=micro, status="cuda_out_of_memory")
        samples.append(sample)
        events.emit("benchmark", **sample)
        opt.zero_grad(set_to_none=True)
        del opt, heads, adapters
        improve_lora._free_cuda()
        if sample["status"] != "ok":
            break
    restore(model, initial)
    actual = snapshot(model)
    if any(not improve_lora._same_state(initial[k], actual[k]) for k in initial):
        raise ValueError("Benchmark did not restore the exact common initialization")
    if not any(r["status"] == "ok" for r in samples):
        raise RuntimeError("CUDA batch-4 pilot failed; no training was started")
    chosen = min((r for r in samples if r["status"] == "ok"), key=lambda r: r["seconds_per_step"])
    result = dict(candidates=samples, selected_microbatch=chosen["microbatch"],
                  estimated_lora_train_seconds=1250 * chosen["seconds_per_step"], discarded_steps=True)
    write(out / "benchmark.json", result)
    return result

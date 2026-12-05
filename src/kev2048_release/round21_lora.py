"""Five-epoch, matched 4k teacher-only comparison of all LoRA versus head-only."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from . import experiment, improve, improve_lora, native, round15_review
from . import round21_lora_fit as fit
from .assets import FILES
from .data import digest, read, write
from .preparation import RunLock, identity


TRAIN = Path("runs/round14-keep-teacher-128-20261124/data/train.jsonl")
DEV = Path("runs/round15-selection-learnability-20261124/data/panel.jsonl")
BINDING = Path("runs/round18-hard-fit-4k-20261124/fit/resolved-config.json")
OFFICIAL = Path("assets/official-kev")
BASE = Path("assets/qwen-base")
SEED = 96730100
EPOCHS = 5
BATCH = 16


def prepare(out):
    from kev.checkpoint import Checkpoint, write_meta

    rows, panel = read(TRAIN), read(DEV)
    if len(rows) != 4000 or len(panel) != 256:
        raise ValueError("Expected the original 4k and fixed 256-board development panel")
    if digest(TRAIN) != "311bbe349d63acd6121db8aa939051343b70343df512e96d3c485ad015e7cdc2":
        raise ValueError("The original 4k training data changed")
    if digest(DEV) != "ec688a74aa2a89fd43ba99bb439dea40e2b1b64aedbe381ed5a7227bd69919bc":
        raise ValueError("The fixed development panel changed")
    binding = improve.read_json(BINDING)
    source = binding["source_e50"][str(SEED)]
    if digest(Path(source["path"])) != source["sha256"]:
        raise ValueError("The original epoch50 initialization changed")
    reserved = improve.read_json(Path("runs/preparation-20261123/plan.json"))["seeds"]["final_test"]
    if (identity(reserved) != binding["final_test_seed_list_sha256"] or len(set(reserved)) != 500
            or {r["episode_seed"] for r in rows + panel} & set(reserved)
            or {r["episode_seed"] for r in rows} & {r["episode_seed"] for r in panel}
            or {identity(r["d4_canonical"]) for r in rows} & {identity(r["d4_canonical"]) for r in panel}):
        raise ValueError("Training, development and reserved-test partitions must stay separate")
    state = torch.load(source["path"], map_location="cpu", weights_only=True)["state"]
    initial = out / "initial"
    if not initial.exists():
        pending = out / "initial.pending"
        pending.mkdir(exist_ok=True)
        for name in FILES:
            shutil.copyfile(OFFICIAL / name, pending / name)
        meta = deepcopy(Checkpoint(str(OFFICIAL.resolve())).meta)
        meta.head, meta.temperature = state["head_state"], 1.0
        meta.extra = {**meta.extra, "round21_source": source}
        write_meta(str(pending), meta)
        pending.rename(initial)
    ck = Checkpoint(str(initial.resolve()))
    if not improve_lora._same_state(ck.meta.head, state["head_state"]):
        raise ValueError("Common initialization is not the actual epoch50 head")
    for name in FILES:
        if digest(initial / name) != digest(OFFICIAL / name):
            raise ValueError("Common encoder initialization differs from the official adapter")
    population = read(Path("runs/round18-hard-fit-4k-20261124/population/rows.jsonl"))
    hard = [r["index"] for r in population if r["group"] == "hard" and r["teacher_audit"]["stable_best_set"]]
    # All audited difficult rows plus deterministic, label-independent coverage.
    sample = list(hard)
    for i in experiment.stratified_indices(rows, 512) + fit.order(4000, SEED, 0):
        if len(sample) == 512:
            break
        if i not in sample:
            sample.append(i)
    if len(hard) != 103 or len(sample) != 512:
        raise ValueError("Unexpected training monitor composition")
    config = dict(version=1, seed=SEED, epochs=EPOCHS, train_rows=4000, effective_batch=BATCH,
                  updates_per_epoch=250, updates_per_arm=1250, rows_seen_per_arm=20000,
                  source=source, head_lr=2e-5, adapter_lr=1e-5, weight_decay=.02, clip=1.0,
                  loss="ordinary teacher best-action-set cross entropy", kl_weight=0, action_cost_weight=0,
                  stage_weighting=False, hard_replay=False, dropout=0,
                  optimizer="fresh AdamW in both arms", initialization="actual R17 seed A epoch50 head plus official LoRA",
                  precision="FP32 weights, encoder, pointer and teacher loss; TF32 disabled",
                  schedule="constant learning rates, five complete epochs; stop only for nonfinite/error",
                  train_monitor_indices=sample, hard_indices=hard, dev_rows=256,
                  evaluation="FP32 matched development each epoch; official merged FP32 single-board endpoint panel",
                  head_control="new unmerged FP32 frozen-feature cache, matched dropout and pointer arithmetic",
                  primary_comparison="paired fixed epochs 1 through 5, including terminal epoch5; best development loss is descriptive",
                  final_test_seeds_used=0, gameplay=False,
                  inputs={str(p.resolve()): digest(p) for p in [TRAIN, DEV, BINDING, Path(source["path"]),
                          initial / "head.pt", *[initial / n for n in FILES]]})
    config["identity"] = identity(config)
    improve.lock_json(out / "configuration.json", config)
    return config, rows, panel, initial


def _atomic_torch(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_model(initial):
    tok, model, meta = improve_lora._unmerged(BASE.resolve(), initial.resolve())
    fit.no_dropout(model)
    return tok, model, meta


def _encodings(tok, model, rows):
    return [native.record(tok, model, r) for r in rows]


def verify_paths(model, rows, encoded, micro):
    """Check the newly introduced cache, then report shape-dependent FP32 drift."""
    indices = experiment.stratified_indices(rows, 32)
    subset = [rows[i] for i in indices]
    enc = [encoded[i] for i in indices]
    opt, heads, _ = fit.optimizer(model, False)
    features = []
    for start in range(0, len(enc), micro):
        features.extend(fit.encoded_features(model, enc[start:start + micro]))
    live = fit.predict(model, enc, subset, micro)
    cached = fit.predict(model, enc, subset, micro, features)
    error = max(abs(a - b) for x, y in zip(live, cached, strict=True)
                for a, b in zip(x["probabilities"], y["probabilities"], strict=True))
    if error != 0 or any(x["predicted"] != y["predicted"] for x, y in zip(live, cached, strict=True)):
        raise ValueError(f"Same-shape cached/live FP32 paths differ: {error}")
    original = improve_lora._head_state(model)
    group = list(range(16))
    fit.update(model, opt, subset, enc, group, micro, heads, [], features=features)
    cached_head = improve_lora._head_state(model)
    model.head.load_state_dict(original)
    opt, heads, _ = fit.optimizer(model, False)
    fit.update(model, opt, subset, enc, group, micro, heads, [])
    live_head = improve_lora._head_state(model)
    if not improve_lora._same_state(cached_head, live_head):
        raise ValueError("Same-shape cached/live head optimizer updates differ")
    model.head.load_state_dict(original)
    opt.zero_grad(set_to_none=True)
    single = fit.predict(model, enc, subset, 1)
    drift = max(abs(a - b) for x, y in zip(single, live, strict=True)
                for a, b in zip(x["probabilities"], y["probabilities"], strict=True))
    flips = sum(x["predicted"] != y["predicted"] for x, y in zip(single, live, strict=True))
    if drift > 1e-4 or flips:
        raise ValueError(f"FP32 batch-shape drift too large: {drift}, {flips} flips/32")
    return dict(probe_rows=32, cache_live_max_abs_probability_error=error,
                cache_live_one_step_bitwise=True, batch_single_probability_drift=drift,
                batch_single_argmax_disagreements=flips, tolerance=dict(probability=1e-4, argmax=0))


def pilot(out, config, rows, panel, initial, events):
    if (out / "pilot.json").exists():
        previous = improve.read_json(out / "pilot.json")
        if previous["configuration_identity"] != config["identity"]:
            raise ValueError("Pilot configuration changed")
        return previous
    tok, model, _ = _load_model(initial)
    encoded = _encodings(tok, model, rows)
    longest = sorted(range(len(rows)), key=lambda i: len(encoded[i]["ids"]), reverse=True)[:16]
    frozen = improve_lora._base_digest(model)
    timing = fit.benchmark(model, rows, encoded, longest, out, events)
    verification = verify_paths(model, rows, encoded, timing["selected_microbatch"])
    if improve_lora._base_digest(model) != frozen:
        raise ValueError("The pilot changed the frozen backbone")
    result = dict(configuration_identity=config["identity"], benchmark=timing, verification=verification,
                  trainable_head=sum(p.numel() for p in model.head.parameters()),
                  trainable_lora=sum(p.numel() for n, p in model.lm.named_parameters() if improve_lora._adapter_parameter(n)),
                  frozen_base_sha256=frozen, token_lengths=dict(min=min(len(e["ids"]) for e in encoded),
                  max=max(len(e["ids"]) for e in encoded)), discarded_steps=True)
    write(out / "pilot.json", result)
    del model, tok
    improve_lora._free_cuda()
    return result


def cache_initial(out, config, model, encoded, dev_encoded, micro, events, execution_id):
    path = out / "initial-fp32.features.pt"
    manifest_path = out / "initial-fp32.features.json"
    if manifest_path.exists():
        manifest = improve.read_json(manifest_path)
        if (manifest["identity"] != config["identity"] or manifest["execution_identity"] != execution_id
                or manifest["microbatch"] != micro or digest(path) != manifest["sha256"]):
            raise ValueError("Initial FP32 feature cache mismatch")
        payload = torch.load(path, weights_only=True, map_location="cuda")
        return payload["train"], payload["dev"]
    payload = {}
    for label, enc in (("train", encoded), ("dev", dev_encoded)):
        values = []
        for start in range(0, len(enc), micro):
            values.extend([(q.cpu(), k.cpu()) for q, k in fit.encoded_features(model, enc[start:start + micro])])
            if len(values) % 512 == 0 or len(values) == len(enc):
                events.emit("initial_feature_cache", split=label, rows=len(values), total=len(enc))
        payload[label] = values
    _atomic_torch(path, payload)
    write(manifest_path, dict(identity=config["identity"], execution_identity=execution_id,
                             microbatch=micro, sha256=digest(path),
                             encoder="official unmerged FP32 encoder; no dropout"))
    return tuple([(q.cuda(), k.cuda()) for q, k in payload[key]] for key in ("train", "dev"))


def _resume(folder, run_id):
    if not (folder / "resume.json").exists():
        return None
    ptr = improve.read_json(folder / "resume.json")
    if ptr["identity"] != run_id or ptr["file"] not in ("resume-0.pt", "resume-1.pt"):
        raise ValueError("Invalid resume identity or path")
    path = folder / ptr["file"]
    if digest(path) != ptr["sha256"]:
        raise ValueError("Resume checkpoint checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected_steps = (payload["epoch"] - 1) * 250 + payload["offset"] // BATCH
    if (payload["identity"] != run_id or not 1 <= payload["epoch"] <= EPOCHS + 1
            or not 0 <= payload["offset"] <= 4000 or payload["offset"] % BATCH
            or len(payload["history"]) != payload["epoch"] - 1
            or any(int(s["step"]) != expected_steps for s in payload["optimizer"]["state"].values())):
        raise ValueError("Invalid resume counters, history or Adam state")
    return payload


def _save_resume(folder, run_id, model, opt, epoch, offset, history, loss_sum, generation):
    path = folder / f"resume-{generation % 2}.pt"
    payload = dict(identity=run_id, model=fit.snapshot(model), optimizer=opt.state_dict(), epoch=epoch,
                   offset=offset, history=history, loss_sum=loss_sum, generation=generation)
    _atomic_torch(path, payload)
    write(folder / "resume.json", dict(identity=run_id, file=path.name, sha256=digest(path)))


def _checkpoint(folder, model, meta, initial, arm, epoch):
    from kev.checkpoint import write_meta
    from safetensors.torch import save_file
    folder.mkdir(exist_ok=True)
    for name in FILES:
        if name == "adapter_model.safetensors" and arm == "lora":
            save_file(improve_lora._adapter_state(model), folder / name, metadata={"format": "pt"})
        else:
            shutil.copyfile(initial / name, folder / name)
    saved = replace(meta, head=improve_lora._head_state(model), temperature=1.0,
                    extra={**meta.extra, "round21": dict(arm=arm, epoch=epoch, training_dropout=0)})
    write_meta(str(folder), saved)


def score(model, encoded, rows, panel_encoded, panel, config, micro, features=None, dev_features=None):
    indices = config["train_monitor_indices"]
    sample_rows = [rows[i] for i in indices]
    train_pred = fit.predict(model, [encoded[i] for i in indices], sample_rows, micro,
                             None if features is None else [features[i] for i in indices])
    dev_pred = fit.predict(model, panel_encoded, panel, micro, dev_features)
    hard = set(config["hard_indices"])
    hard_rows = [rows[i] for i in indices if i in hard]
    hard_pred = [p for i, p in zip(indices, train_pred, strict=True) if i in hard]
    return dict(train_monitor=fit.metrics(sample_rows, train_pred), train_hard=fit.metrics(hard_rows, hard_pred), dev=fit.metrics(panel, dev_pred),
                panel=round15_review.score(panel, dev_pred)), dict(train_monitor=train_pred, dev=dev_pred)


def trial(out, config, pilot_result, model, meta, initial, rows, panel, encoded, dev_encoded,
          initial_state, train_features, dev_features, arm, events):
    folder = out / arm
    folder.mkdir(exist_ok=True)
    run_id = identity([config["identity"], pilot_result, arm])
    if (folder / "result.json").exists():
        result = improve.read_json(folder / "result.json")
        if result["identity"] != run_id:
            raise ValueError("Completed trial identity changed")
        return result
    fit.restore(model, initial_state)
    fit.no_dropout(model)
    opt, heads, adapters = fit.optimizer(model, arm == "lora", config["head_lr"], config["adapter_lr"])
    micro = pilot_result["benchmark"]["selected_microbatch"]
    features, dev_feats = (None, None) if arm == "lora" else (train_features, dev_features)
    state = _resume(folder, run_id)
    history, current_epoch, offset, loss_sum, generation = [], 1, 0, 0.0, 0
    if state:
        fit.restore(model, state["model"])
        opt.load_state_dict(state["optimizer"])
        history, current_epoch, offset = state["history"], state["epoch"], state["offset"]
        loss_sum, generation = state["loss_sum"], state["generation"]
    started = time.monotonic()
    while current_epoch <= EPOCHS:
        sequence = fit.order(len(rows), SEED, current_epoch)
        torch.manual_seed(SEED + current_epoch)
        while offset < len(sequence):
            group = sequence[offset:offset + BATCH]
            stats = fit.update(model, opt, rows, encoded, group, micro, heads, adapters, features)
            loss_sum += stats["loss_sum"]
            offset += len(group)
            step = offset // BATCH
            if step % 25 == 0 or offset == len(sequence):
                generation += 1
                _save_resume(folder, run_id, model, opt, current_epoch, offset, history, loss_sum, generation)
                events.emit("fit", arm=arm, epoch=current_epoch, step=step, total_steps=250,
                            mean_train_loss=loss_sum / offset, **{k: stats[k] for k in ("head_grad", "adapter_grad", "grad_norm")})
        report, predictions = score(model, encoded, rows, dev_encoded, panel, config, micro, features, dev_feats)
        report.update(epoch=current_epoch, online_train_loss=loss_sum / len(rows), order_sha256=identity(sequence))
        history.append(report)
        epoch_dir = folder / f"epoch-{current_epoch:03d}"
        epoch_dir.mkdir(exist_ok=True)
        write(epoch_dir / "metrics.json", report)
        write(epoch_dir / "predictions.json", predictions)
        _checkpoint(epoch_dir / "checkpoint", model, meta, initial, arm, current_epoch)
        events.emit("epoch_complete", arm=arm, epoch=current_epoch, train=report["train_monitor"], dev=report["dev"])
        current_epoch += 1
        offset, loss_sum = 0, 0.0
        generation += 1
        _save_resume(folder, run_id, model, opt, current_epoch, offset, history, loss_sum, generation)
    full_pred = fit.predict(model, encoded, rows, micro, features)
    write(folder / "train-predictions.json", full_pred)
    final_state = fit.snapshot(model)
    adapter_changed = not improve_lora._same_state(final_state["adapter"], initial_state["adapter"])
    if adapter_changed != (arm == "lora"):
        raise ValueError("Adapter mutation does not match the declared arm")
    if improve_lora._base_digest(model) != pilot_result["frozen_base_sha256"]:
        raise ValueError("A frozen backbone weight changed during training")
    best = min(history, key=lambda x: (x["dev"]["teacher_loss"], x["epoch"]))
    result = dict(identity=run_id, status="completed", arm=arm, completed_epochs=EPOCHS,
                  optimizer_updates=EPOCHS * 250, train_rows_seen=EPOCHS * len(rows),
                  elapsed_seconds_this_invocation=time.monotonic() - started, history=history,
                  endpoint=history[-1], descriptive_best_epoch=best["epoch"], full_train=fit.metrics(rows, full_pred),
                  adapter_changed=adapter_changed, frozen_backbone_unchanged=True, final_test_seeds_used=0)
    write(folder / "result.json", result)
    opt.zero_grad(set_to_none=True)
    return result


def fp32_endpoints(out, panel, events):
    result = {}
    for arm, ck in (("initial", out / "initial"), ("head", out / "head/epoch-005/checkpoint"),
                    ("lora", out / "lora/epoch-005/checkpoint")):
        path = out / f"{arm}-fp32-panel.json"
        if path.exists():
            saved = improve.read_json(path)
            if saved["checkpoint_head_sha256"] != digest(ck / "head.pt") or saved["checkpoint_adapter_sha256"] != digest(ck / "adapter_model.safetensors"):
                raise ValueError("FP32 endpoint checkpoint changed")
        else:
            tok, model, _ = native.local_model(BASE.resolve(), ck.resolve(), "cuda")
            predictions = improve_lora._native_probabilities(tok, model, panel, float("inf"))
            saved = dict(metrics=fit.metrics(panel, predictions), panel=round15_review.score(panel, predictions),
                         predictions=predictions, checkpoint_head_sha256=digest(ck / "head.pt"),
                         checkpoint_adapter_sha256=digest(ck / "adapter_model.safetensors"))
            write(path, saved)
            del model, tok
            improve_lora._free_cuda()
        result[arm] = {k: saved[k] for k in ("metrics", "panel")}
        events.emit("fp32_endpoint", arm=arm, metrics=saved["metrics"])
    return result


def run(out, phase):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        native.configure(SimpleNamespace(device="cuda", threads=2))
        events = experiment.Events(out)
        config, rows, panel, initial = prepare(out)
        pilot_result = pilot(out, config, rows, panel, initial, events)
        if phase == "pilot":
            return pilot_result
        if (out / "result.json").exists():
            return improve.read_json(out / "result.json")
        tok, model, meta = _load_model(initial)
        frozen = improve_lora._base_digest(model)
        if frozen != pilot_result["frozen_base_sha256"]:
            raise ValueError("The loaded frozen backbone differs from the verified pilot")
        manifest = dict(configuration_identity=config["identity"], pilot_sha256=digest(out / "pilot.json"),
                        code={str(p): digest(p) for p in (Path(__file__), Path(fit.__file__))},
                        frozen_base_sha256=frozen, runtime=native._encoding_identity(tok, model, meta, "cuda"))
        improve.lock_json(out / "execution.json", manifest)
        encoded, dev_encoded = _encodings(tok, model, rows), _encodings(tok, model, panel)
        initial_state = fit.snapshot(model)
        micro = pilot_result["benchmark"]["selected_microbatch"]
        train_features, dev_features = cache_initial(out, config, model, encoded, dev_encoded, micro, events, identity(manifest))
        probe = fit.order(4000, SEED, 1)[:64]
        live = fit.predict(model, [encoded[i] for i in probe], [rows[i] for i in probe], micro)
        cached = fit.predict(model, [], [rows[i] for i in probe], micro, [train_features[i] for i in probe])
        err = max(abs(a - b) for x, y in zip(live, cached, strict=True)
                  for a, b in zip(x["probabilities"], y["probabilities"], strict=True))
        flips = sum(x["predicted"] != y["predicted"] for x, y in zip(live, cached, strict=True))
        write(out / "shuffle-cache-parity.json", dict(rows=64, probability_error=err, argmax_disagreements=flips))
        if err > 1e-4 or flips:
            raise ValueError("Frozen cache and actual shuffled batches give different policies")
        baseline, predictions = score(model, encoded, rows, dev_encoded, panel, config, micro, train_features, dev_features)
        write(out / "baseline-fp32.json", dict(metrics=baseline, predictions=predictions))
        results = {}
        for arm in ("head", "lora"):
            results[arm] = trial(out, config, pilot_result, model, meta, initial, rows, panel, encoded, dev_encoded,
                                 initial_state, train_features, dev_features, arm, events)
        del model, tok, train_features, dev_features
        improve_lora._free_cuda()
        endpoints = fp32_endpoints(out, panel, events)
        result = dict(status="completed", configuration_identity=config["identity"], baseline=baseline,
                      trials=results, fp32_endpoints=endpoints, fresh_games=0, final_test_seeds_used=0,
                      promoted=False, verification_level="focused loss/cache/gradient checks and FP32 endpoint panel")
        write(out / "result.json", result)
        events.emit("completed", status="completed", final_test_seeds_used=0)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "run"), default="run")
    args = parser.parse_args()
    result = run(args.out, args.phase)
    print(json.dumps({k: v for k, v in result.items() if k in ("status", "benchmark", "verification")}), flush=True)


if __name__ == "__main__":
    main()

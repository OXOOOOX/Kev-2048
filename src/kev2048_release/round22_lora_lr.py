"""Three-epoch lower-LoRA-LR experiment with immutable R21 matched controls."""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from . import experiment, improve, improve_lora, native, round15_review
from . import round21_lora as previous, round21_lora_fit as fit
from .assets import FILES
from .data import digest, read, write
from .preparation import RunLock, identity


PARENT = Path("runs/round21-lora-fp32-4k-20261124")
EPOCHS = 3
ADAPTER_LR = 2e-6


def recipe(parent):
    config = deepcopy(parent)
    for key in ("identity", "inputs"):
        config.pop(key)
    config.update(epochs=EPOCHS, adapter_lr=ADAPTER_LR, updates_per_arm=750, rows_seen_per_arm=12000,
                  schedule="constant learning rates; three complete epochs; stop only for nonfinite/error",
                  primary_comparison="same epochs 1-3 versus archived R21 head and original-LR LoRA",
                  head_control="reuse immutable R21 same-epoch results without retraining")
    return config


def assert_optimizer(opt, config):
    groups = opt.param_groups
    if (len(groups) != 2 or [g["lr"] for g in groups] != [config["head_lr"], config["adapter_lr"]]
            or any(g["weight_decay"] != config["weight_decay"] for g in groups)
            or any(tuple(g["betas"]) != (.9, .999) or g["eps"] != 1e-8 for g in groups)):
        raise ValueError("Optimizer recipe differs from the registered low-LR comparison")


def restore_optimizer(opt, state, config):
    groups = state["param_groups"]
    if (len(groups) != len(opt.param_groups)
            or [len(g["params"]) for g in groups] != [len(g["params"]) for g in opt.param_groups]
            or [g["lr"] for g in groups] != [config["head_lr"], config["adapter_lr"]]):
        raise ValueError("Refusing a resume optimizer from another arm or learning rate")
    opt.load_state_dict(state)
    assert_optimizer(opt, config)


def _check_hashes(hashes):
    for path, sha in hashes.items():
        if digest(Path(path)) != sha:
            raise ValueError("An experiment input or reused reference changed: " + path)


def prepare(out):
    parent = improve.read_json(PARENT / "configuration.json")
    execution = improve.read_json(PARENT / "execution.json")
    result = improve.read_json(PARENT / "result.json")
    if result["status"] != "completed" or result["configuration_identity"] != parent["identity"]:
        raise ValueError("R22 requires the completed, matching R21 FP32 experiment")
    _check_hashes({**parent["inputs"], **execution["code"]})
    rows, panel = read(previous.TRAIN), read(previous.DEV)
    if (len(rows), len(panel), parent["effective_batch"], parent["updates_per_epoch"]) != (4000, 256, 16, 250):
        raise ValueError("The matched data and batch sizes changed")
    binding = improve.read_json(previous.BINDING)
    reserved = improve.read_json(Path("runs/preparation-20261123/plan.json"))["seeds"]["final_test"]
    if (len(set(reserved)) != 500 or identity(reserved) != binding["final_test_seed_list_sha256"]
            or {r["episode_seed"] for r in rows + panel} & set(reserved)
            or {r["episode_seed"] for r in rows} & {r["episode_seed"] for r in panel}
            or {identity(r["d4_canonical"]) for r in rows} & {identity(r["d4_canonical"]) for r in panel}):
        raise ValueError("Training, development or reserved-test partition overlap")
    paths = [PARENT / name for name in ("configuration.json", "execution.json", "pilot.json", "result.json",
        "baseline-fp32.json", "initial-fp32.features.json", "initial-fp32.features.pt", "initial-fp32-panel.json")]
    references = {}
    for arm in ("head", "lora"):
        references[arm] = []
        for epoch in range(1, EPOCHS + 1):
            directory = PARENT / arm / f"epoch-{epoch:03d}"
            metrics = improve.read_json(directory / "metrics.json")
            if metrics != result["trials"][arm]["history"][epoch - 1]:
                raise ValueError("Archived same-epoch metrics differ from their parent result")
            expected = identity(fit.order(4000, parent["seed"], epoch))
            if metrics["order_sha256"] != expected:
                raise ValueError("Archived control used a different sample order")
            references[arm].append(metrics)
            paths.extend(directory / name for name in ("metrics.json", "predictions.json"))
    # These weights allow a cheap full-4k head read at the matched epoch three.
    paths.append(PARENT / "head/epoch-003/checkpoint/head.pt")
    config = recipe(parent)
    config.update(round=22, parent_run=str(PARENT.resolve()), parent_identity=parent["identity"],
                  microbatch=improve.read_json(PARENT / "pilot.json")["benchmark"]["selected_microbatch"],
                  final_test_seed_list_sha256=identity(reserved),
                  inputs={**parent["inputs"], **execution["code"],
                          **{str(p.resolve()): digest(p) for p in paths}},
                  implementation={str(p.resolve()): digest(p) for p in (Path(__file__), Path(fit.__file__), Path(previous.__file__))},
                  screening="descriptive fixed-epoch comparison; no automatic gameplay or model promotion")
    if config["microbatch"] != 16:
        raise ValueError("Expected the verified physical batch of sixteen")
    config["identity"] = identity(config)
    improve.lock_json(out / "configuration.json", config)
    improve.lock_json(out / "reused-references.json", references)
    return config, execution, rows, panel, references


def _checkpoint(folder, model, meta, config, epoch):
    from kev.checkpoint import write_meta
    from safetensors.torch import save_file
    folder.mkdir(exist_ok=True)
    for name in FILES:
        if name == "adapter_model.safetensors":
            save_file(improve_lora._adapter_state(model), folder / name, metadata={"format": "pt"})
        else:
            shutil.copyfile(PARENT / "initial" / name, folder / name)
    saved = replace(meta, head=improve_lora._head_state(model), temperature=1.0,
                    extra={**meta.extra, "round22": dict(identity=config["identity"], epoch=epoch,
                           head_lr=config["head_lr"], adapter_lr=config["adapter_lr"], training_dropout=0)})
    write_meta(str(folder), saved)


def train(out, config, execution, rows, panel, events):
    from kev.model import PointerHead

    folder = out / "lora"
    folder.mkdir(exist_ok=True)
    run_id = identity([config["identity"], "lora-lr-2e-6"])
    if (folder / "result.json").exists():
        saved = improve.read_json(folder / "result.json")
        if saved["identity"] != run_id:
            raise ValueError("Completed low-LR trial identity changed")
        _check_hashes(saved["files"])
        return saved
    tok, model, meta = previous._load_model(PARENT / "initial")
    frozen = improve_lora._base_digest(model)
    runtime = native._encoding_identity(tok, model, meta, "cuda")
    if frozen != execution["frozen_base_sha256"] or runtime != execution["runtime"]:
        raise ValueError("The original base or numerical runtime changed; cached controls cannot be assumed matched")
    improve.lock_json(out / "execution.json", dict(identity=config["identity"], frozen_base_sha256=frozen,
                                                   runtime=runtime, implementation=config["implementation"]))
    encoded, dev_encoded = previous._encodings(tok, model, rows), previous._encodings(tok, model, panel)
    initial = fit.snapshot(model)
    cache_manifest = improve.read_json(PARENT / "initial-fp32.features.json")
    if (cache_manifest["identity"] != config["parent_identity"]
            or cache_manifest["execution_identity"] != identity(execution)
            or cache_manifest["microbatch"] != config["microbatch"]
            or cache_manifest["sha256"] != digest(PARENT / "initial-fp32.features.pt")):
        raise ValueError("Reused initial feature cache is not the verified R21 cache")
    cached = torch.load(PARENT / "initial-fp32.features.pt", weights_only=True, map_location="cuda")
    probe = fit.order(4000, config["seed"], 1)[:32]
    live = fit.predict(model, [encoded[i] for i in probe], [rows[i] for i in probe], 16)
    old = fit.predict(model, [], [rows[i] for i in probe], 16, [cached["train"][i] for i in probe])
    drift = max(abs(a - b) for x, y in zip(live, old, strict=True)
                for a, b in zip(x["probabilities"], y["probabilities"], strict=True))
    flips = sum(a["predicted"] != b["predicted"] for a, b in zip(live, old, strict=True))
    if drift > 1e-4 or flips:
        raise ValueError("Loaded common initialization differs from the archived head-control path")
    write(out / "initial-parity.json", dict(rows=32, probability_error=drift, argmax_disagreements=flips,
                                            frozen_base_unchanged=True, runtime_matches_R21=True))
    # A matched epoch-three head statistic requires only the cached features,
    # never another encoder pass or another head training run.
    head = PointerHead(1024, 256).cuda().eval().requires_grad_(False)
    head.load_state_dict(torch.load(PARENT / "head/epoch-003/checkpoint/head.pt", weights_only=True,
                                   map_location="cpu")["head"])
    head_predictions = fit.predict(SimpleNamespace(head=head), [], rows, 16, cached["train"])
    write(out / "reused-head-epoch3-full-train.json", dict(metrics=fit.metrics(rows, head_predictions),
        panel=round15_review.score(rows, head_predictions), predictions=head_predictions,
        source_epoch=3, new_optimizer_updates=0))
    del head, cached
    opt, heads, adapters = fit.optimizer(model, True, config["head_lr"], config["adapter_lr"])
    assert_optimizer(opt, config)
    if sum(p.numel() for p in heads + adapters) != 11347456:
        raise ValueError("Trainable parameter scope changed")
    state = previous._resume(folder, run_id)
    history, epoch, offset, loss_sum, generation = [], 1, 0, 0.0, 0
    if state:
        if state["epoch"] > EPOCHS + 1 or (state["epoch"] == EPOCHS + 1 and state["offset"]):
            raise ValueError("Resume lies beyond the registered three-epoch budget")
        fit.restore(model, state["model"])
        restore_optimizer(opt, state["optimizer"], config)
        history, epoch, offset = state["history"], state["epoch"], state["offset"]
        loss_sum, generation = state["loss_sum"], state["generation"]
    events.emit("training_start", adapter_lr=config["adapter_lr"], epochs=EPOCHS, resume_epoch=epoch, resume_offset=offset,
                head_control_retrained=False, reference_runtime_matches=True)
    started = time.monotonic()
    while epoch <= EPOCHS:
        sequence = fit.order(len(rows), config["seed"], epoch)
        torch.manual_seed(config["seed"] + epoch)
        assert_optimizer(opt, config)
        while offset < len(sequence):
            group = sequence[offset:offset + config["effective_batch"]]
            stats = fit.update(model, opt, rows, encoded, group, config["microbatch"], heads, adapters)
            offset += len(group)
            loss_sum += stats["loss_sum"]
            step = offset // config["effective_batch"]
            if step % 25 == 0:
                generation += 1
                previous._save_resume(folder, run_id, model, opt, epoch, offset, history, loss_sum, generation)
                events.emit("fit", epoch=epoch, step=step, total_steps=250, mean_train_loss=loss_sum / offset,
                            head_lr=opt.param_groups[0]["lr"], adapter_lr=opt.param_groups[1]["lr"],
                            **{k: stats[k] for k in ("head_grad", "adapter_grad", "grad_norm")})
        metrics, predictions = previous.score(model, encoded, rows, dev_encoded, panel, config, config["microbatch"])
        metrics.update(epoch=epoch, online_train_loss=loss_sum / len(rows), order_sha256=identity(sequence))
        history.append(metrics)
        epoch_dir = folder / f"epoch-{epoch:03d}"
        epoch_dir.mkdir(exist_ok=True)
        write(epoch_dir / "metrics.json", metrics)
        write(epoch_dir / "predictions.json", predictions)
        _checkpoint(epoch_dir / "checkpoint", model, meta, config, epoch)
        events.emit("epoch_complete", epoch=epoch, train=metrics["train_monitor"], hard=metrics["train_hard"],
                    dev=metrics["dev"], panel=metrics["panel"]["all"])
        epoch += 1
        offset, loss_sum = 0, 0.0
        generation += 1
        previous._save_resume(folder, run_id, model, opt, epoch, offset, history, loss_sum, generation)
    full_predictions = fit.predict(model, encoded, rows, config["microbatch"])
    write(folder / "train-predictions.json", full_predictions)
    final_state = fit.snapshot(model)
    changed = [k for k, v in final_state["adapter"].items() if not torch.equal(v, initial["adapter"][k])]
    layers = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in changed})
    if layers != list(range(24)) or improve_lora._base_digest(model) != frozen:
        raise ValueError("Actual parameter updates do not match the frozen-base/all-LoRA scope")
    result = dict(identity=run_id, status="completed", completed_epochs=EPOCHS, optimizer_updates=750,
                  train_rows_seen=12000, elapsed_seconds_this_invocation=time.monotonic() - started,
                  history=history, endpoint=history[-1], full_train=fit.metrics(rows, full_predictions),
                  canonical_full_train=round15_review.score(rows, full_predictions), frozen_base_unchanged=True,
                  changed_adapter_tensors=len(changed), changed_adapter_layers=layers, final_test_seeds_used=0)
    paths = [folder / "train-predictions.json", folder / "resume.json"]
    for e in range(1, EPOCHS + 1):
        directory = folder / f"epoch-{e:03d}"
        paths.extend(directory / n for n in ("metrics.json", "predictions.json"))
        paths.extend(directory / "checkpoint" / n for n in ("head.pt", *FILES))
    result["files"] = {str(p.resolve()): digest(p) for p in paths}
    write(folder / "result.json", result)
    opt.zero_grad(set_to_none=True)
    del model, tok, opt, heads, adapters
    improve_lora._free_cuda()
    return result


def endpoint(out, panel, events):
    checkpoint = out / "lora/epoch-003/checkpoint"
    path = out / "lora-fp32-panel.json"
    fingerprints = {n: digest(checkpoint / n) for n in ("head.pt", *FILES)}
    if path.exists():
        saved = improve.read_json(path)
        if saved["checkpoint_files"] != fingerprints:
            raise ValueError("Evaluated endpoint weights changed")
        return saved
    tok, model, _ = native.local_model(previous.BASE.resolve(), checkpoint.resolve(), "cuda")
    predictions = improve_lora._native_probabilities(tok, model, panel, float("inf"))
    during = improve.read_json(out / "lora/epoch-003/predictions.json")["dev"]
    drift = max(abs(x - y) for a, b in zip(during, predictions, strict=True)
                for x, y in zip(a["probabilities"], b["probabilities"], strict=True))
    flips = sum(a["predicted"] != b["predicted"] for a, b in zip(during, predictions, strict=True))
    saved = dict(metrics=fit.metrics(panel, predictions), panel=round15_review.score(panel, predictions),
                 predictions=predictions, checkpoint_files=fingerprints,
                 batch_vs_native=dict(probability_error=drift, argmax_disagreements=flips))
    write(path, saved)
    events.emit("fp32_endpoint", metrics=saved["metrics"], panel=saved["panel"]["all"], parity=saved["batch_vs_native"])
    del model, tok
    improve_lora._free_cuda()
    return saved


def run(out):
    out = out.resolve()
    parent = PARENT.resolve()
    if out == parent or out.is_relative_to(parent) or parent.is_relative_to(out):
        raise ValueError("Use a dedicated output directory separate from the immutable R21 archive")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        native.configure(SimpleNamespace(device="cuda", threads=2))
        config, execution, rows, panel, references = prepare(out)
        if (out / "result.json").exists():
            result = improve.read_json(out / "result.json")
            if result["configuration_identity"] != config["identity"]:
                raise ValueError("Completed comparison identity changed")
            return result
        events = experiment.Events(out)
        trial = train(out, config, execution, rows, panel, events)
        final = endpoint(out, panel, events)
        comparison = [dict(epoch=e, head=references["head"][e - 1], original_lr_lora=references["lora"][e - 1],
                           low_lr_lora=trial["history"][e - 1]) for e in range(1, EPOCHS + 1)]
        _check_hashes(config["inputs"])
        _check_hashes(config["implementation"])
        result = dict(status="completed", configuration_identity=config["identity"], trial=trial,
                      comparison=comparison, fp32_endpoint=final,
                      reused_head_full_train=improve.read_json(out / "reused-head-epoch3-full-train.json")["metrics"],
                      head_training_updates_added=0, fresh_games=0, final_test_seeds_used=0, promoted=False,
                      verification_level="two focused LR/resume tests, reused R21 checks, initial/native endpoint checks")
        write(out / "result.json", result)
        events.emit("completed", status="completed", final_test_seeds_used=0, head_training_updates_added=0)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print(json.dumps(dict(status=result["status"], final_test_seeds_used=result["final_test_seeds_used"])), flush=True)


if __name__ == "__main__":
    main()

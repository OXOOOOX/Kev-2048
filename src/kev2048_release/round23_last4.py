"""Same-4k last-four-LoRA training: three epochs, conditional continuation to five."""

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
from . import round21_lora as previous, round21_lora_fit as fit, round22_lora_lr as low
from . import round23_scope as scope
from .assets import FILES
from .data import digest, read, write
from .preparation import RunLock, identity


PARENT = low.PARENT
LOW_PARENT = Path("runs/round22-lora-low-lr-4k-20261124")


def prepare(out):
    parent = improve.read_json(PARENT / "configuration.json")
    execution = improve.read_json(PARENT / "execution.json")
    old = improve.read_json(PARENT / "result.json")
    low_config = improve.read_json(LOW_PARENT / "configuration.json")
    low_result = improve.read_json(LOW_PARENT / "result.json")
    if (old["status"] != "completed" or low_result["status"] != "completed"
            or old["configuration_identity"] != parent["identity"]
            or low_result["configuration_identity"] != low_config["identity"]
            or low_config["parent_identity"] != parent["identity"]):
        raise ValueError("Matched R21 and R22 references must be complete and bound")
    low._check_hashes({**parent["inputs"], **execution["code"], **low_config["inputs"], **low_config["implementation"]})
    rows, panel = read(previous.TRAIN), read(previous.DEV)
    binding = improve.read_json(previous.BINDING)
    reserved = improve.read_json(Path("runs/preparation-20261123/plan.json"))["seeds"]["final_test"]
    if ((len(rows), len(panel), parent["effective_batch"]) != (4000, 256, 16)
            or len(set(reserved)) != 500 or identity(reserved) != binding["final_test_seed_list_sha256"]
            or {r["episode_seed"] for r in rows + panel} & set(reserved)
            or {r["episode_seed"] for r in rows} & {r["episode_seed"] for r in panel}
            or {identity(r["d4_canonical"]) for r in rows} & {identity(r["d4_canonical"]) for r in panel}):
        raise ValueError("Data budget or reserved-test isolation changed")
    references = {}
    paths = [PARENT / n for n in ("configuration.json", "execution.json", "result.json", "pilot.json",
        "baseline-fp32.json", "initial-full-train.json", "initial-fp32.features.json", "initial-fp32.features.pt",
        "head/train-predictions.json")]
    paths.extend(LOW_PARENT / n for n in ("configuration.json", "execution.json", "result.json",
                                         "reused-head-epoch3-full-train.json"))
    for name, folder, history in (("head", PARENT / "head", old["trials"]["head"]["history"]),
                                  ("full_lora", LOW_PARENT / "lora", low_result["trial"]["history"])):
        if len(history) != (5 if name == "head" else 3):
            raise ValueError("Unexpected archived epoch coverage")
        references[name] = history
        for e, metrics in enumerate(history, 1):
            directory = folder / f"epoch-{e:03d}"
            if (improve.read_json(directory / "metrics.json") != metrics
                    or metrics["order_sha256"] != identity(fit.order(4000, parent["seed"], e))):
                raise ValueError("Reference metrics or example ordering changed")
            paths.extend(directory / n for n in ("metrics.json", "predictions.json"))
    config = deepcopy(parent)
    for key in ("identity", "inputs", "epochs", "updates_per_arm", "rows_seen_per_arm"):
        config.pop(key)
    config.update(round=23, parent_run=str(PARENT.resolve()), low_lr_reference_run=str(LOW_PARENT.resolve()),
                  parent_identity=parent["identity"], first_epochs=3, maximum_epochs=5,
                  update_budget=[750, 1250], exposure_budget=[12000, 20000], adapter_lr=2e-6,
                  trainable_layers=list(scope.LAYERS), frozen_adapter_layers=list(range(20)),
                  head_parameters=524800, adapter_parameters=1803776, adapter_tensors=62,
                  microbatch=16, continuation_policy=scope.GATE_POLICY,
                  schedule="constant LR; first3; sealed development gate before update751; passing gate continues to5",
                  head_control="reuse R21 head epochs1-5 without retraining",
                  primary_comparison="matched same-epoch head and R22 full-LoRA 2e-6 (available only epochs1-3)",
                  screening="fixed epoch3 plus conditional epoch5; no new gameplay or promotion",
                  final_test_seed_list_sha256=identity(reserved),
                  inputs={**parent["inputs"], **execution["code"], **low_config["inputs"], **low_config["implementation"],
                          **{str(p.resolve()): digest(p) for p in paths}},
                  implementation={str(p.resolve()): digest(p) for p in (Path(__file__), Path(scope.__file__))})
    if (low_config["adapter_lr"], low_config["head_lr"], low_config["microbatch"]) != (2e-6, config["head_lr"], 16):
        raise ValueError("The archived full-LoRA low-LR recipe is not matched")
    config["identity"] = identity(config)
    improve.lock_json(out / "configuration.json", config)
    improve.lock_json(out / "reused-references.json", references)
    return config, execution, rows, panel, references


def checkpoint(folder, model, meta, config, epoch):
    from kev.checkpoint import write_meta
    from safetensors.torch import save_file

    folder.mkdir(exist_ok=True)
    for name in FILES:
        if name == "adapter_model.safetensors":
            # Export all existing adapters, including the unchanged first20.
            save_file(improve_lora._adapter_state(model), folder / name, metadata={"format": "pt"})
        else:
            shutil.copyfile(PARENT / "initial" / name, folder / name)
    saved = replace(meta, head=improve_lora._head_state(model), temperature=1.0,
                    extra={**meta.extra, "round23": dict(identity=config["identity"], epoch=epoch,
                        trainable_layers=config["trainable_layers"], head_lr=config["head_lr"],
                        adapter_lr=config["adapter_lr"], training_dropout=0)})
    write_meta(str(folder), saved)


def seal_gate(out, config, history, baseline):
    decision = scope.continuation(history[:3], baseline, config["continuation_policy"])
    for e, metrics in enumerate(history[:3], 1):
        if improve.read_json(out / f"lora/epoch-{e:03d}/metrics.json") != metrics:
            raise ValueError("Gate evidence differs from the complete-epoch training history")
    decision.update(configuration_identity=config["identity"], evaluated_after_updates=750,
        metric_files={str((out / f"lora/epoch-{e:03d}/metrics.json").resolve()):
                      digest(out / f"lora/epoch-{e:03d}/metrics.json") for e in (1, 2, 3)})
    improve.lock_json(out / "continuation.json", decision)
    return decision


def train(out, config, execution, rows, panel, events):
    folder = out / "lora"
    folder.mkdir(exist_ok=True)
    run_id = identity([config["identity"], "last4-lora-and-head"])
    if (folder / "result.json").exists():
        saved = improve.read_json(folder / "result.json")
        if saved["identity"] != run_id:
            raise ValueError("Completed last-four trial identity changed")
        low._check_hashes(saved["files"])
        return saved
    tok, model, meta = previous._load_model(PARENT / "initial")
    frozen = improve_lora._base_digest(model)
    runtime = native._encoding_identity(tok, model, meta, "cuda")
    if frozen != execution["frozen_base_sha256"] or runtime != execution["runtime"]:
        raise ValueError("The common initialization or numerical runtime changed")
    initial = fit.snapshot(model)
    encoded, dev_encoded = previous._encodings(tok, model, rows), previous._encodings(tok, model, panel)
    cache_manifest = improve.read_json(PARENT / "initial-fp32.features.json")
    if (cache_manifest["identity"] != config["parent_identity"]
            or cache_manifest["execution_identity"] != identity(execution)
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
        raise ValueError("Initial last-four path differs from archived controls")
    write(out / "initial-parity.json", dict(rows=32, probability_error=drift, argmax_disagreements=flips))
    del cached
    opt, heads, adapters, scope_info = scope.optimizer(model, config)
    if (scope_info["head_parameters"], scope_info["adapter_parameters"], scope_info["adapter_tensors"],
            scope_info["frozen_adapter_tensors"]) != (524800, 1803776, 62, 310):
        raise ValueError("Actual trainable parameter scope changed")
    improve.lock_json(out / "execution.json", dict(identity=config["identity"], frozen_base_sha256=frozen,
        runtime=runtime, scope=scope_info, implementation=config["implementation"]))
    state = previous._resume(folder, run_id)
    baseline = improve.read_json(PARENT / "baseline-fp32.json")["metrics"]
    history, epoch, offset, loss_sum, generation, target = [], 1, 0, 0.0, 0, 3
    decision = None
    if state:
        fit.restore(model, state["model"])
        scope.adapter_changes(initial["adapter"], state["model"]["adapter"], require_updates=False)
        scope.restore_optimizer(opt, state["optimizer"], config)
        history, epoch, offset = state["history"], state["epoch"], state["offset"]
        loss_sum, generation = state["loss_sum"], state["generation"]
        if len(history) >= 3:
            if (epoch > 4 or offset > 0) and not (out / "continuation.json").exists():
                raise ValueError("Training beyond epoch3 has no prior sealed continuation decision")
            decision = seal_gate(out, config, history, baseline)
            target = decision["target_epochs"]
            if not decision["extend_to_five"] and (epoch != 4 or offset):
                raise ValueError("A rejected gate cannot have further training updates")
    events.emit("training_start", layers=list(scope.LAYERS), trainable_parameters=2328576,
                head_lr=config["head_lr"], adapter_lr=config["adapter_lr"], resume_epoch=epoch,
                resume_offset=offset, target_epochs=target, head_control_retrained=False)
    started = time.monotonic()
    while epoch <= target:
        sequence = fit.order(len(rows), config["seed"], epoch)
        torch.manual_seed(config["seed"] + epoch)
        low.assert_optimizer(opt, config)
        while offset < len(sequence):
            group = sequence[offset:offset + 16]
            stats = fit.update(model, opt, rows, encoded, group, 16, heads, adapters)
            offset += len(group)
            loss_sum += stats["loss_sum"]
            step = offset // 16
            if epoch == 1 and step == 1:
                proof = scope.audit_gradients(model)
                proof.update(scope.adapter_changes(initial["adapter"], fit.snapshot(model)["adapter"]))
                write(out / "first-update-scope.json", proof)
                events.emit("first_update_scope", **proof)
            if step % 25 == 0:
                scope.audit_gradients(model)
                generation += 1
                previous._save_resume(folder, run_id, model, opt, epoch, offset, history, loss_sum, generation)
                events.emit("fit", epoch=epoch, step=step, total_steps=250, target_epochs=target,
                    mean_train_loss=loss_sum / offset,
                    **{k: stats[k] for k in ("head_grad", "adapter_grad", "grad_norm")})
        metrics, predictions = previous.score(model, encoded, rows, dev_encoded, panel, config, 16)
        changes = scope.adapter_changes(initial["adapter"], fit.snapshot(model)["adapter"])
        metrics.update(epoch=epoch, online_train_loss=loss_sum / len(rows), order_sha256=identity(sequence))
        history.append(metrics)
        directory = folder / f"epoch-{epoch:03d}"
        directory.mkdir(exist_ok=True)
        write(directory / "metrics.json", metrics)
        write(directory / "predictions.json", predictions)
        write(directory / "scope.json", changes)
        checkpoint(directory / "checkpoint", model, meta, config, epoch)
        events.emit("epoch_complete", epoch=epoch, train=metrics["train_monitor"], hard=metrics["train_hard"],
                    dev=metrics["dev"], panel=metrics["panel"]["all"], early=metrics["panel"]["64"])
        epoch += 1
        offset, loss_sum = 0, 0.0
        generation += 1
        previous._save_resume(folder, run_id, model, opt, epoch, offset, history, loss_sum, generation)
        if epoch == 4:
            decision = seal_gate(out, config, history, baseline)
            target = decision["target_epochs"]
            events.emit("continuation_decision", **decision)
    if decision is None or len(history) != target:
        raise ValueError("No complete gate-governed endpoint")
    full_predictions = fit.predict(model, encoded, rows, 16)
    write(folder / "train-predictions.json", full_predictions)
    changes = scope.adapter_changes(initial["adapter"], fit.snapshot(model)["adapter"])
    if improve_lora._base_digest(model) != frozen:
        raise ValueError("Frozen base changed")
    result = dict(identity=run_id, status="completed", completed_epochs=target, optimizer_updates=target * 250,
        train_rows_seen=target * 4000, elapsed_seconds_this_invocation=time.monotonic() - started,
        history=history, endpoint=history[-1], continuation=decision, scope=scope_info, **changes,
        full_train=fit.metrics(rows, full_predictions), canonical_full_train=round15_review.score(rows, full_predictions),
        frozen_base_unchanged=True, final_test_seeds_used=0)
    paths = [folder / "train-predictions.json", folder / "resume.json", out / "continuation.json",
             out / "first-update-scope.json", out / "execution.json"]
    for e in range(1, target + 1):
        directory = folder / f"epoch-{e:03d}"
        paths.extend(directory / n for n in ("metrics.json", "predictions.json", "scope.json"))
        paths.extend(directory / "checkpoint" / n for n in ("head.pt", *FILES))
    result["files"] = {str(p.resolve()): digest(p) for p in paths}
    write(folder / "result.json", result)
    opt.zero_grad(set_to_none=True)
    del model, tok, opt, heads, adapters
    improve_lora._free_cuda()
    return result


def endpoint(out, panel, epoch, events):
    checkpoint = out / f"lora/epoch-{epoch:03d}/checkpoint"
    path = out / "lora-fp32-panel.json"
    fingerprints = {n: digest(checkpoint / n) for n in ("head.pt", *FILES)}
    if path.exists():
        saved = improve.read_json(path)
        if saved["epoch"] != epoch or saved["checkpoint_files"] != fingerprints:
            raise ValueError("Evaluated endpoint binding changed")
        return saved
    tok, model, _ = native.local_model(previous.BASE.resolve(), checkpoint.resolve(), "cuda")
    predictions = improve_lora._native_probabilities(tok, model, panel, float("inf"))
    during = improve.read_json(out / f"lora/epoch-{epoch:03d}/predictions.json")["dev"]
    drift = max(abs(x - y) for a, b in zip(during, predictions, strict=True)
                for x, y in zip(a["probabilities"], b["probabilities"], strict=True))
    flips = sum(a["predicted"] != b["predicted"] for a, b in zip(during, predictions, strict=True))
    saved = dict(epoch=epoch, metrics=fit.metrics(panel, predictions), panel=round15_review.score(panel, predictions),
                 predictions=predictions, checkpoint_files=fingerprints,
                 batch_vs_native=dict(probability_error=drift, argmax_disagreements=flips))
    write(path, saved)
    events.emit("fp32_endpoint", epoch=epoch, panel=saved["panel"]["all"], parity=saved["batch_vs_native"])
    del model, tok
    improve_lora._free_cuda()
    return saved


def run(out):
    out = out.resolve()
    for archive in (PARENT.resolve(), LOW_PARENT.resolve()):
        if out == archive or out.is_relative_to(archive) or archive.is_relative_to(out):
            raise ValueError("Use a dedicated output directory separate from the immutable archives")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        native.configure(SimpleNamespace(device="cuda", threads=2))
        config, execution, rows, panel, references = prepare(out)
        if (out / "result.json").exists():
            result = improve.read_json(out / "result.json")
            if result["configuration_identity"] != config["identity"]:
                raise ValueError("Completed comparison identity changed")
            low._check_hashes(result["trial"]["files"])
            if digest(out / "lora-fp32-panel.json") != result["fp32_endpoint_sha256"]:
                raise ValueError("Completed endpoint evidence changed")
            return result
        events = experiment.Events(out)
        trial = train(out, config, execution, rows, panel, events)
        n = trial["completed_epochs"]
        final = endpoint(out, panel, n, events)
        comparison = [dict(epoch=e, head=references["head"][e - 1],
                           full_lora=references["full_lora"][e - 1] if e <= 3 else None,
                           last4_lora=trial["history"][e - 1]) for e in range(1, n + 1)]
        if n == 3:
            head_full = improve.read_json(LOW_PARENT / "reused-head-epoch3-full-train.json")["metrics"]
        else:
            head_full = improve.read_json(PARENT / "result.json")["trials"]["head"]["full_train"]
        low._check_hashes(config["inputs"])
        low._check_hashes(config["implementation"])
        result = dict(status="completed", configuration_identity=config["identity"], trial=trial,
            comparison=comparison, fp32_endpoint=final, fp32_endpoint_sha256=digest(out / "lora-fp32-panel.json"),
            reused_head_full_train=dict(epoch=n, metrics=head_full), head_training_updates_added=0,
            fresh_games=0, final_test_seeds_used=0, promoted=False,
            verification_level="three focused scope/gate tests, reused runtime checks, epoch scope and terminal export checks")
        write(out / "result.json", result)
        events.emit("completed", completed_epochs=n, optimizer_updates=n * 250,
                    extended=trial["continuation"]["extend_to_five"], final_test_seeds_used=0)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    result = run(parser.parse_args().out)
    print(json.dumps(dict(status=result["status"], epochs=result["trial"]["completed_epochs"],
                          final_test_seeds_used=0)), flush=True)


if __name__ == "__main__":
    main()

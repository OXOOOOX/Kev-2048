"""Run the 4k comparison with 203 original max-128 teacher positions restored."""

import argparse
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import experiment, improve, round12_games, round13_fresh, round14_data
from .data import digest
from .preparation import Budget, RunLock, identity
from .round6_order import artifacts
from .staged_gameplay import read_object


ARM = "keep-teacher-128-4000-kl0"


def _inputs(out, teacher, onpolicy, fresh):
    pinned = {}
    t0, _, _, _ = round13_fresh._source(teacher, round12_games.CONTROL, pinned)
    t1, _, _, _ = round13_fresh._source(onpolicy, round12_games.ARM, pinned)
    proof = read_object(fresh / "verification.json")
    fresh_summary = read_object(fresh / "result.json")
    fresh_report = read_object(fresh / "gameplay/result.json")
    seeds = round13_fresh.SEEDS
    if (fresh_summary["status"] != "completed" or fresh_summary["stage"] != "paired_30"
            or fresh_summary["games_per_arm"] != len(seeds) or fresh_summary["fresh_games"] != 60
            or fresh_summary["final_test_seeds_used"] != 0 or fresh_report["all_fresh"]["seeds"] != seeds
            or fresh_report["reference_id"] != round12_games.CONTROL or fresh_report["candidate_id"] != round12_games.ARM
            or read_object(fresh / "plan.json")["source_runs"] != [str(teacher), str(onpolicy)]
            or proof["files_sha256"]["result.json"] != digest(fresh / "result.json")
            or proof["files_sha256"]["gameplay/result.json"] != digest(fresh / "gameplay/result.json")
            or t0["config"] != t1["config"] or t0["initial_head_sha256"] != t1["initial_head_sha256"]
            or t0["training_recipe"] != t1["training_recipe"] or t0["frozen_files"] != t1["frozen_files"]):
        raise ValueError("Expected the frozen matched training and the complete 30-opening comparison")
    data = round14_data.prepare(out, teacher, onpolicy)
    if data["restored_rows"] != 203 or data["final_test_seeds_used"] != 0:
        raise ValueError("The restored data does not satisfy the registered comparison")
    from . import round14_fit

    source_files = {str(path): digest(path) for path in
                    (Path(__file__), Path(round14_fit.__file__), Path(round14_data.__file__),
                     fresh / "result.json", fresh / "gameplay/result.json", fresh / "verification.json")}
    resolved = dict(schema_version=1, arm=ARM, config=t0["config"], baseline_run=str(teacher),
                    baseline_identity=t0["identity"], onpolicy_run=str(onpolicy), onpolicy_identity=t1["identity"],
                    fresh_run=str(fresh), game_seeds=seeds, training_recipe=t0["training_recipe"],
                    initial_head_sha256=t0["initial_head_sha256"], frozen_files=t0["frozen_files"],
                    dev_file_sha256=t0["dev_file_sha256"], panel_file_sha256=t0["data_files"]["panel.jsonl"],
                    data_manifest_sha256=digest(out / "data/manifest.json"),
                    train_file_sha256=data["files"]["train.jsonl"], restored_rows=203,
                    inputs_sha256={**pinned, **source_files},
                    final_seed_list_sha256=data["final_test_seed_list_sha256"], final_test_seeds_used=0)
    resolved["identity"] = identity(resolved)
    improve.lock_json(out / "resolved-config.json", resolved)
    return resolved, data


def run(teacher, onpolicy, fresh, out, *, train_only=False):
    teacher, onpolicy, fresh, out = (Path(x).resolve() for x in (teacher, onpolicy, fresh, out))
    config = read_object(teacher / "resolved-config.json")["config"]
    protected = (teacher, onpolicy, fresh, *(Path(config[k]).resolve() for k in ("base", "checkpoint", "data", "preparation")))
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in protected):
        raise ValueError("The restored experiment needs a separate output directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        previous = improve.read_json(out / "result.json")
        if previous and previous["artifacts"] != artifacts(out):
            raise ValueError("Completed experiment evidence differs from its archive")
        resolved, data = _inputs(out, teacher, onpolicy, fresh)
        from . import round14_fit

        events = experiment.Events(out)
        if not previous:
            from . import native

            native.configure(SimpleNamespace(device=config["device"], threads=config["threads"]))
        scope = (nullcontext(SimpleNamespace(deadline=float("inf"))) if previous else
                 Budget(Path(config["preparation"]), "round14-keep-teacher:" + resolved["identity"][:12], 16 * 3600))
        with scope as budget:
            training = round14_fit.train(out, resolved, data, events, budget.deadline)
            candidate = round14_fit.candidate_for(out, training)
            improve.lock_json(out / "candidate.json", dict(identity=resolved["identity"], candidate=candidate,
                                                          final_test_seeds_used=0))
            panel = round14_fit.evaluate_panel(out, resolved)
            if train_only:
                return dict(status="trained", best_epoch=training["best_epoch"], final_test_seeds_used=0)
            from . import round14_games

            gc.collect()
            gameplay = round14_games.run(out, resolved, candidate, budget.deadline)
            if (gameplay["status"] != "completed" or gameplay["fresh_games"] != 30
                    or gameplay["reference_games_reused"] != 60
                    or any(x["final_test_seeds_used"] != 0 for x in (training, panel, gameplay))
                    or any(digest(Path(path)) != sha for path, sha in resolved["inputs_sha256"].items())):
                raise ValueError("Game counts, seed isolation or frozen evidence checks failed")
            result = dict(status="completed", identity=resolved["identity"], arm=ARM, fresh_games=30,
                          reused_games=60, final_test_seeds_used=0, training="training/result.json",
                          data="data/manifest.json", panel="panel.json", gameplay="gameplay/result.json",
                          artifacts=artifacts(out))
            improve.lock_json(out / "result.json", result)
            if not previous:
                events.emit("completed", status="completed", fresh_games=30, reused_games=60)
            return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--teacher", type=Path, required=True)
    cli.add_argument("--onpolicy", type=Path, required=True)
    cli.add_argument("--fresh", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--train-only", action="store_true")
    args = cli.parse_args()
    done = run(args.teacher, args.onpolicy, args.fresh, args.out, train_only=args.train_only)
    print(json.dumps({k: v for k, v in done.items() if k != "artifacts"}))

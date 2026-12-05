"""CPU-only, exact-RNG teacher forks of the two sealed Round 10/11 policies.

These counterfactual continuations are diagnostic evidence, never gameplay
evaluation episodes or training examples.  No native model module is imported.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics
import sys

from .data import digest, read, write
from .game import Game, flatten, legal, nested
from .gameplay_episode import Episode
from .preparation import ROOT, RunLock, identity, load_plan, stop_reason
from .teacher import Teacher


ARMS = ("scale-4000-kl0", "teacher-4000-kl0")
COHORTS = {"old10": list(range(2711239100, 2711239110)),
           "new20": list(range(2711239110, 2711239130))}
CHECKPOINTS = ((64, 128), (128, 256))
OLD = ROOT / "runs/round10-teacher-4k-20261123"
NEW = ROOT / "runs/round11-teacher-30-20261123"
OUTPUT = NEW / "takeover"


def canonical(value):
    return json.loads(json.dumps(value, allow_nan=False))


def object_at(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object: " + str(path))
    return value


def lock_json(path, value):
    if path.exists():
        if object_at(path) != canonical(value):
            raise ValueError("Existing takeover evidence changed: " + str(path))
    else:
        write(path, value)


def tuple_tree(value):
    return tuple(tuple_tree(item) for item in value) if isinstance(value, list) else value


def snapshot(game):
    return dict(board=nested(game.state), score=game.score, turn=game.turn,
                rng_state=canonical(game.rng.getstate()), rng_sha256=identity(game.rng.getstate()))


def restore(saved):
    rng = random.Random()
    rng.setstate(tuple_tree(saved["rng_state"]))
    game = Game(flatten(saved["board"]), rng, saved["score"], saved["turn"])
    if snapshot(game) != saved:
        raise ValueError("A takeover fork did not restore the exact board and RNG state")
    return game


def replay_source(path, seed, metadata, cap):
    """Validate the immutable model log, then independently capture first reaches."""
    if any(not (path / name).is_file() for name in ("identity.json", "moves.jsonl", "result.json")):
        raise ValueError("A complete source episode is required: " + str(path))
    verified = Episode(path, seed, metadata, cap=cap)
    if verified.completed is None:
        raise ValueError("An unfinished source episode cannot be diagnosed")
    game = Game.seeded(seed)
    captures, first_reaches = {}, {}
    rows = read(path / "moves.jsonl")
    for row in rows:
        before = nested(game.state)
        gain, spawn = game.step(row["action"])
        actual = (before, nested(game.state), game.turn, game.score, gain, spawn, max(game.state))
        expected = (row["before"], row["after"], row["turn"], row["score"], row["gained"], row["spawn"], row["max_tile"])
        if actual != expected:
            raise ValueError("Independent seeded replay differs from the source trajectory")
        for tile in (64, 128, 256):
            if tile not in first_reaches and max(game.state) >= tile:
                first_reaches[tile] = game.turn
                if tile in (64, 128):
                    captures[tile] = snapshot(game)
    if snapshot(game) != snapshot(verified.game):
        raise ValueError("Independent and policy-log replay disagree, including final RNG state")
    return verified.completed, captures, first_reaches, snapshot(game)


def continuation(saved, target, cap, teacher):
    """Start after the checkpoint move's spawn; stop at target or original limit."""
    game = restore(saved)
    moves = []
    while max(game.state) < target and stop_reason(game, cap) is None:
        before = nested(game.state)
        rng_before = identity(game.rng.getstate())
        options = legal(game.state)
        values = teacher.values(game.state)
        if list(values) != options:
            raise ValueError("Teacher actions differ from the independent legal-action order")
        action = max(options, key=values.get)
        gain, spawn = game.step(action)
        moves.append(dict(turn=game.turn, before=before, after=nested(game.state),
                          action=action, legal_moves=options, action_values=values,
                          gained=gain, spawn=spawn, score=game.score, max_tile=max(game.state),
                          rng_before_sha256=rng_before, rng_after_sha256=identity(game.rng.getstate())))
    ending = "diagnostic_target" if max(game.state) >= target else stop_reason(game, cap)
    return moves, dict(success=max(game.state) >= target, stop=ending,
                       added_steps=game.turn - saved["turn"], endpoint=snapshot(game),
                       max_tile=max(game.state), score=game.score, absolute_turn=game.turn)


def source_bundle(root, cohort, expected_checkpoints=None):
    source = root / "gameplay"
    resolved = object_at(source / "resolved-config.json")
    report = object_at(source / "result.json")
    protocol = object_at(source / "inference-plan.json")
    seeds = COHORTS[cohort]
    if (resolved["identity"] != identity({k: v for k, v in resolved.items() if k != "identity"})
            or resolved["seeds"] != seeds or set(resolved["candidates"]) != set(ARMS)
            or report.get("status") != "completed" or report["identity"] != resolved["identity"]
            or report["inference"] != protocol or protocol["identity"] != resolved["identity"]
            or resolved["cap"] != 5000 or resolved["target_tile"] != 2048
            or resolved["dtype"] != "fp32" or resolved["temperature"] != 1.0
            or report["final_test_seeds_used"] != 0 or resolved["final_test_seeds_used"] != 0):
        raise ValueError("Source gameplay identity, seeds, stopping rules or completion differ")
    if expected_checkpoints is not None and resolved["checkpoint_files"] != expected_checkpoints:
        raise ValueError("The new twenty games must use the same two checkpoints as the old ten")
    files = {str(source / name): digest(source / name) for name in
             ("resolved-config.json", "result.json", "inference-plan.json")}
    records, forks = {}, {}
    for arm in ARMS:
        checkpoint = Path(resolved["checkpoints"][arm])
        for name, sha in resolved["checkpoint_files"][arm].items():
            if digest(checkpoint / name) != sha:
                raise ValueError("Source checkpoint changed: " + str(checkpoint / name))
            files[str(checkpoint / name)] = sha
        source_rows = report["results"][arm]
        by_seed = {row["seed"]: row for row in source_rows}
        if len(source_rows) != len(seeds) or set(by_seed) != set(seeds):
            raise ValueError("Source report must have one completed row per authorized seed")
        records[arm], forks[arm] = {}, {}
        for seed in seeds:
            path = source / arm / str(seed)
            metadata = dict(run_identity=resolved["identity"], arm=arm, split="gameplay_dev",
                            checkpoint_head_sha256=resolved["checkpoint_files"][arm]["head.pt"],
                            device="cuda", dtype="fp32", temperature=1.0)
            result, captures, reaches, final = replay_source(path, seed, metadata, resolved["cap"])
            if result != by_seed[seed] or digest(path / "result.json") != report["episode_sha256"][arm][str(seed)]:
                raise ValueError("Source summary or result checksum differs from its replay")
            for name in ("identity.json", "moves.jsonl", "result.json"):
                files[str(path / name)] = digest(path / name)
            records[arm][seed] = result
            forks[arm][seed] = dict(captures=captures, first_reaches=reaches, final=final)
    if cohort == "old10":
        archive = object_at(root / "result.json")
        if archive["status"] != "completed" or archive["final_test_seeds_used"] != 0:
            raise ValueError("Old ten games require their completed Round 10 archive")
        for path, sha in files.items():
            item = Path(path)
            if item.is_relative_to(root) and archive["artifacts"][item.relative_to(root).as_posix()] != sha:
                raise ValueError("Old source differs from its Round 10 archive: " + path)
        files[str(root / "result.json")] = digest(root / "result.json")
    seal = dict(cohort=cohort, source=str(source), identity=resolved["identity"], seeds=seeds,
                checkpoint_files=resolved["checkpoint_files"], source_files=files,
                final_seed_list_sha256=resolved["final_seed_list_sha256"], final_test_seeds_used=0)
    return seal, records, forks, resolved


def branch_record(out, protocol, seal, arm, seed, checkpoint, target, model, details, teacher):
    saved = details["captures"][checkpoint]
    source = Path(seal["source"]) / arm / str(seed)
    fork = dict(schema_version=1, protocol_identity=protocol["identity"], cohort=seal["cohort"],
                source_run_identity=seal["identity"], arm=arm, seed=seed,
                checkpoint_head_sha256=seal["checkpoint_files"][arm]["head.pt"],
                source_files={name: seal["source_files"][str(source / name)] for name in
                              ("identity.json", "moves.jsonl", "result.json")},
                checkpoint_tile=checkpoint, target_tile=target, cap=5000, start=saved,
                original_final=details["final"], model_reaches_target=model["max_tile"] >= target,
                model_first_target_turn=details["first_reaches"].get(target))
    fork["identity"] = identity(fork)
    folder = out / "branches" / seal["cohort"] / arm / str(seed) / f"{checkpoint}-to-{target}"
    folder.mkdir(parents=True, exist_ok=True)
    lock_json(folder / "fork.json", fork)
    moves, ending = continuation(saved, target, 5000, teacher)
    # A second run from the serialized RNG state independently checks every
    # teacher value, chosen action, transition, spawn and final RNG hash.
    replay_moves, replay_end = continuation(object_at(folder / "fork.json")["start"], target, 5000, teacher)
    if moves != replay_moves or ending != replay_end:
        raise ValueError("Deterministic teacher takeover did not reproduce exactly")
    move_path = folder / "moves.jsonl"
    if move_path.exists():
        if read(move_path) != moves:
            raise ValueError("Existing teacher continuation changed")
    else:
        temporary = folder / "moves.tmp"
        temporary.write_text("".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                                     for row in moves), encoding="utf-8")
        temporary.replace(move_path)
    result = dict(identity=fork["identity"], cohort=seal["cohort"], arm=arm, seed=seed,
                  checkpoint_tile=checkpoint, target_tile=target, source_turn=saved["turn"],
                  model_success=fork["model_reaches_target"], teacher_success=ending["success"],
                  rescued=ending["success"] and not fork["model_reaches_target"],
                  model_first_target_turn=fork["model_first_target_turn"],
                  model_original_final_max_tile=model["max_tile"], teacher=ending,
                  moves_sha256=digest(move_path), fork_sha256=digest(folder / "fork.json"),
                  verification=dict(source_full_replay=True, exact_post_spawn_rng=True,
                                    teacher_recomputed_twice=True, diagnostic_only=True))
    lock_json(folder / "result.json", result)
    return result


def aggregate_results(results, seeds):
    output = {}
    for arm in ARMS:
        output[arm] = {}
        for checkpoint, target in CHECKPOINTS:
            rows = [row for row in results if row["arm"] == arm and row["seed"] in seeds
                    and row["checkpoint_tile"] == checkpoint]
            steps = [row["teacher"]["added_steps"] for row in rows]
            output[arm][f"{checkpoint}-to-{target}"] = dict(
                source_games=len(seeds), eligible_games=len(rows),
                ineligible_games=len(seeds)-len(rows), eligible_seeds=[row["seed"] for row in rows],
                model_successes=sum(row["model_success"] for row in rows),
                teacher_successes=sum(row["teacher_success"] for row in rows),
                rescued=sum(row["rescued"] for row in rows),
                teacher_failures=sum(not row["teacher_success"] for row in rows),
                both_fail=sum(not row["teacher_success"] and not row["model_success"] for row in rows),
                model_only=sum(row["model_success"] and not row["teacher_success"] for row in rows),
                rescued_seeds=[row["seed"] for row in rows if row["rescued"]],
                teacher_failed_seeds=[row["seed"] for row in rows if not row["teacher_success"]],
                teacher_end_max_tiles=dict(Counter(str(row["teacher"]["max_tile"]) for row in rows)),
                teacher_stop_reasons=dict(Counter(row["teacher"]["stop"] for row in rows)),
                teacher_added_steps=dict(total=sum(steps), mean=statistics.mean(steps) if steps else None,
                                         median=statistics.median(steps) if steps else None,
                                         min=min(steps) if steps else None, max=max(steps) if steps else None))
    return output


def run(cohort="all30"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with RunLock(OUTPUT):
        old_seal, old_records, old_forks, old_resolved = source_bundle(OLD, "old10")
        prep_path = Path(old_resolved["config"]["preparation"])
        plan = load_plan(prep_path)
        final_seeds = plan["seeds"]["final_test"]
        if (len(set(final_seeds)) != 500 or identity(final_seeds) != old_seal["final_seed_list_sha256"]
                or set(COHORTS["old10"] + COHORTS["new20"]).intersection(final_seeds)):
            raise ValueError("Diagnostic seeds conflict with the reserved final seeds")
        calibration = object_at(prep_path / "calibration.json")
        if calibration["selected_depth"] != 3:
            raise ValueError("The takeover must use the qualified depth-three teacher")
        teacher = Teacher(plan["teacher_dir"], 3)
        protocol = dict(schema_version=1, scope="CPU teacher takeover diagnostic only",
                        checkpoints=CHECKPOINTS, cap=5000, teacher_depth=3,
                        teacher_manifest_sha256=digest(Path(plan["teacher_dir"]) / "manifest.json"),
                        teacher_dll_sha256=teacher.manifest["dll_sha256"],
                        implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in
                            ("round11_takeover.py", "game.py", "teacher.py", "gameplay_episode.py", "preparation.py", "data.py")},
                        python=sys.version, cohorts=COHORTS, final_test_seeds_used=0,
                        randomization="Exact post-checkpoint RNG state is cloned, not reseeded. Different actions change empty-cell lists and random-choice rejection; later RNG positions and spawn locations may diverge.",
                        model_comparator="Original model suffix from the identical checkpoint; success means its original completed trajectory reaches the target.")
        protocol["identity"] = identity(protocol)
        lock_json(OUTPUT / "protocol.json", protocol)
        bundles = [(old_seal, old_records, old_forks)]
        if cohort == "all30":
            new_seal, records, forks, new_resolved = source_bundle(NEW, "new20", old_seal["checkpoint_files"])
            if (new_seal["final_seed_list_sha256"] != old_seal["final_seed_list_sha256"]
                    or new_resolved["cap"] != old_resolved["cap"]):
                raise ValueError("New and old gameplay stopping/reservation protocols differ")
            bundles.append((new_seal, records, forks))
        results, source_seals = [], {}
        for seal, records, forks in bundles:
            source_seals[seal["cohort"]] = seal
            lock_json(OUTPUT / (seal["cohort"] + "-source.json"), seal)
            for arm in ARMS:
                for seed in seal["seeds"]:
                    for checkpoint, target in CHECKPOINTS:
                        if checkpoint in forks[arm][seed]["captures"]:
                            results.append(branch_record(OUTPUT, protocol, seal, arm, seed, checkpoint, target,
                                                         records[arm][seed], forks[arm][seed], teacher))
            for path, sha in seal["source_files"].items():
                if digest(path) != sha:
                    raise ValueError("Source evidence changed during the CPU diagnostic: " + path)
        summaries = {name: aggregate_results(results, COHORTS[name]) for name in source_seals}
        if cohort == "all30":
            summaries["all30"] = aggregate_results(results, COHORTS["old10"] + COHORTS["new20"])
        report = dict(status="completed", cohort=cohort, protocol_identity=protocol["identity"],
                      source_identities={name: seal["identity"] for name, seal in source_seals.items()},
                      summaries=summaries, branches=results, final_test_seeds_used=0,
                      diagnostic_branches=len(results), gameplay_results_modified=False,
                      interpretation="Conditional recoverability among games entering each checkpoint. A teacher rescue shows this realized state remained recoverable under the teacher; these adaptive forks are not independent full games or a success-rate benchmark.")
        lock_json(OUTPUT / (cohort + ".json"), report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("old10", "all30"), default="all30")
    args = parser.parse_args()
    result = run(args.cohort)
    print(json.dumps({key: result[key] for key in ("status", "cohort", "diagnostic_branches", "summaries")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

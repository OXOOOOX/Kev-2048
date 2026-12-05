"""Reproducible preparation only: seed reservation, teacher calibration and episodes."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import uuid

from .data import digest, read, write
from .game import DIRS, Game, legal, nested, slide
from .teacher import Teacher

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("teacher", "official", "stock", "perturbed")
_LOCKS = {}


class RunLock:
    """Process-owned, reentrant OS lock; the kernel releases it on a crash."""
    def __init__(self, out):
        self.key = (os.getpid(), str(out.resolve()))
        self.path = out / "run.lock"

    def __enter__(self):
        if self.key in _LOCKS:
            _LOCKS[self.key][1] += 1
            return self
        stream = self.path.open("a+b")
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            stream.close()
            raise RuntimeError("Another process owns this preparation run") from error
        _LOCKS[self.key] = [stream, 1]
        return self

    def __exit__(self, *error):
        item = _LOCKS[self.key]
        item[1] -= 1
        if item[1] == 0:
            item[0].close()
            del _LOCKS[self.key]


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def initialize(out, teacher_dir):
    out.mkdir(parents=True, exist_ok=False)
    # Each seed belongs to one purpose and one source before any games are run.
    groups = {}
    next_seed = 2611230000
    for name, count in [("teacher_calibration", 100), ("gameplay_dev", 100), ("final_test", 500),
                        *[(f"{split}/{policy}", 1000 if split == "train" else 200)
                          for split in ("train", "dev") for policy in POLICIES]]:
        groups[name] = list(range(next_seed, next_seed + count))
        next_seed += count
    reserved = set(s for seeds in groups.values() for s in seeds)
    historical = {r["episode_seed"] for split in ("train", "dev")
                  for r in read(ROOT / "data/stock_scale" / (split + ".jsonl"))}
    historical.update(range(202618, 202623))
    if reserved & historical:
        raise ValueError("New seeds overlap known historical episodes")
    config = dict(schema_version=1, created_at=datetime.now(timezone.utc).isoformat(),
        scope="preparation_only_no_training", teacher_dir=str(teacher_dir.resolve()),
        teacher_manifest_sha256=digest(teacher_dir / "manifest.json"), workers=6,
        teacher_depths=[3, 4, 5], teacher_required_successes=95, teacher_games=100,
        chance_cutoff=1e-4, target_tile=2048, cap=5000, perturb_probability=.10,
        budget_seconds=24 * 3600, preparation_and_development_limit_seconds=16 * 3600,
        teacher_limit_seconds=2 * 3600, final_test_reserved_seconds=8 * 3600,
        targets=dict(train=8000, dev=2000, train_subset=2000, dev_min_episodes=200,
            per_episode_cap=20, min_ply_spacing=5, source_ratios=[.4, .2, .2, .2],
            stage_ratios=[.3, .3, .4], tie_range_fraction=.01),
        seeds=groups, implementation_sha256={name: digest(Path(__file__).with_name(name))
            for name in ("preparation.py", "teacher.py", "game.py")})
    write(out / "plan.json", config)
    write(out / "plan-lock.json", {"plan_sha256": digest(out / "plan.json")})
    write(out / "budget.json", dict(elapsed_seconds=0.0, calibration_seconds=0.0, sessions=[]))
    (out / "episodes").mkdir()
    return dict(run=str(out), reserved_seeds=len(reserved), final_test_seeds=500)


def load_plan(out):
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    if digest(out / "plan.json") != json.loads((out / "plan-lock.json").read_text())["plan_sha256"]:
        raise ValueError("Preparation plan changed; use a new run directory")
    if digest(Path(plan["teacher_dir"]) / "manifest.json") != plan["teacher_manifest_sha256"]:
        raise ValueError("Teacher build changed; use a new run directory")
    for name, sha in plan["implementation_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("Preparation implementation changed: " + name)
    return plan


class Budget:
    """Persistent conservative wall-clock ledger. An interrupted session is charged on resume."""
    def __init__(self, out, phase, seconds):
        self.path = out / "budget.json"
        self.phase, self.limit = phase, seconds
        self.lock = RunLock(out)

    def __enter__(self):
        self.lock.__enter__()
        try:
            return self._start()
        except BaseException:
            self.lock.__exit__(None, None, None)
            raise

    def _start(self):
        self.state = json.loads(self.path.read_text())
        if self.state.get("active"):
            old = self.state.pop("active")
            elapsed = max(0, time.time() - old["started_unix"])
            self.state["elapsed_seconds"] += elapsed
            if old["phase"] == "calibration":
                self.state["calibration_seconds"] += elapsed
            self.state["sessions"].append(dict(**old, seconds=elapsed, interrupted=True))

        remaining = min(self.limit, 16 * 3600 - self.state["elapsed_seconds"])
        if self.phase == "calibration":
            remaining = min(remaining, 7200 - self.state["calibration_seconds"])
        if remaining <= 0:
            write(self.path, self.state)
            raise RuntimeError("Preparation computation budget exhausted")
        self.start = time.monotonic()
        self.state["active"] = dict(phase=self.phase, started_unix=time.time())
        write(self.path, self.state)
        self.deadline = time.time() + remaining
        return self

    def __exit__(self, *error):
        elapsed = time.monotonic() - self.start
        active = self.state.pop("active")
        self.state["elapsed_seconds"] += elapsed
        if self.phase == "calibration":
            self.state["calibration_seconds"] += elapsed
        self.state["sessions"].append(dict(**active, seconds=elapsed, error=bool(error[0])))
        try:
            write(self.path, self.state)
        finally:
            self.lock.__exit__(*error)


def stop_reason(game, cap):
    if max(game.state) >= 2048:
        return "target"
    if not legal(game.state):
        return "terminal"
    if game.turn >= cap:
        return "capped"
    return None


def transition(game, action, values=None, probabilities=None):
    before, options = game.state, legal(game.state)
    gained, spawn = game.step(action)
    return dict(seed=game.seed, turn=game.turn, before=nested(before), after=nested(game.state),
        action=action, legal_moves=options, gained=gained, spawn=spawn, score=game.score,
        max_tile=max(game.state), action_values=values, probabilities=probabilities,
        stop=stop_reason(game, game.cap))


def finish_episode(path, game, moves, metadata, started):
    jsonl(path / "moves.jsonl", moves)
    result = dict(**metadata, seed=game.seed, turn=game.turn, score=game.score, max_tile=max(game.state),
        stop=stop_reason(game, game.cap), elapsed_seconds=time.perf_counter() - started,
        moves_sha256=digest(path / "moves.jsonl"))
    write(path / "result.json", result)
    return result


def verify_episode(path, expected=None):
    result = json.loads((path / "result.json").read_text())
    if expected and any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("Episode identity mismatch: " + str(path))
    if digest(path / "moves.jsonl") != result["moves_sha256"]:
        raise ValueError("Episode digest mismatch: " + str(path))
    game = Game.seeded(result["seed"])
    rows = read(path / "moves.jsonl")
    for row in rows:
        if row["seed"] != result["seed"] or row["before"] != nested(game.state) or row["legal_moves"] != legal(game.state):
            raise ValueError("Episode state/seed/legal mismatch")
        gained, spawn = game.step(row["action"])
        if (row["turn"], row["after"], row["gained"], row["spawn"], row["score"], row["max_tile"], row["stop"]) != (
            game.turn, nested(game.state), gained, spawn, game.score, max(game.state), stop_reason(game, result["cap"])):
            raise ValueError("Episode transition mismatch")
        if row["stop"] and row is not rows[-1]:
            raise ValueError("Moves after episode stop")
    if not rows or (result["turn"], result["score"], result["max_tile"], result["stop"]) != (
            game.turn, game.score, max(game.state), stop_reason(game, result["cap"])) or not result["stop"]:
        raise ValueError("Incomplete or inconsistent episode")
    return result, rows


def prepare_episode_directory(path):
    """Preserve orphan outputs outside the completed-episode tree before replaying."""
    if (path / "result.json").exists():
        raise ValueError("Completed episodes must be verified, not overwritten")
    if path.exists() and any(path.iterdir()):
        run = next(parent for parent in path.parents if (parent / "plan.json").exists())
        target = run / "incomplete" / ("-".join(path.relative_to(run).parts) + "-" + uuid.uuid4().hex)
        target.parent.mkdir(exist_ok=True)
        path.rename(target)
    path.mkdir(parents=True, exist_ok=True)


def teacher_episode(task):
    folder, depth, path, seed, split, policy, cap, deadline, perturb = task
    path = Path(path)
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    expected = dict(seed=seed, split=split, source_policy=policy, cap=cap,
                    teacher_depth=depth, teacher_dll_sha256=manifest["dll_sha256"])
    if (path / "result.json").exists():
        return verify_episode(path, expected)[0]
    if time.time() >= deadline:
        return dict(seed=seed, stop="budget", completed=False)
    prepare_episode_directory(path)
    teacher = Teacher(folder, depth)
    game = Game.seeded(seed)
    game.seed, game.cap = seed, cap
    rng = random.Random(seed ^ 0xBAD2048)
    started = time.perf_counter()
    moves = []
    while not stop_reason(game, cap):
        if time.time() >= deadline:
            return dict(seed=seed, stop="budget", completed=False)
        values = teacher.values(game.state)
        action = max(values, key=values.get)
        alternate = [a for a in values if a != action]
        disturbed = policy == "perturbed" and alternate and rng.random() < perturb
        if disturbed:
            action = max(alternate, key=values.get)
        row = transition(game, action, values)
        row["perturbed"] = bool(disturbed)
        moves.append(row)
    return finish_episode(path, game, moves, dict(split=split, source_policy=policy, cap=cap,
        teacher_depth=depth, teacher_dll_sha256=teacher.manifest["dll_sha256"]), started)


def rules_check(teacher_dir):
    teacher = Teacher(teacher_dir)
    rng = random.Random(2048001)
    states = [(2, 2, 2, 2) + (0,) * 12, (2, 2, 4, 0) + (0,) * 12]
    states += [tuple(rng.choice([0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) for _ in range(16))
               for _ in range(2000)]
    for seed in range(20):
        game = Game.seeded(seed)
        for _ in range(80):
            states.append(game.state)
            options = legal(game.state)
            if not options:
                break
            game.step(rng.choice(options))
    for state in states:
        for action in DIRS:
            if teacher.slide(state, action) != slide(state, action)[0]:
                raise ValueError("Python/C++ rule mismatch")
    sample = states[0]
    scores = teacher.values(sample)
    other = Teacher(teacher_dir, 4)
    other.values(sample)
    if scores != teacher.values(sample):
        raise ValueError("Teacher query state leaked")
    return dict(boards=len(states), directions_checked=4 * len(states), passed=True)


def pool_episodes(tasks, workers, progress):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(teacher_episode, task) for task in tasks]
        for future in as_completed(pending):
            result = future.result()
            results.append(result)
            if len(results) % 10 == 0 or len(results) == len(tasks):
                print(json.dumps(dict(phase=progress, completed=len(results), total=len(tasks),
                    reached_2048=sum(r.get("max_tile", 0) >= 2048 for r in results))), flush=True)
    return sorted(results, key=lambda r: r["seed"])


def calibrate(out, seconds=7200):
    plan = load_plan(out)
    depths = []
    with Budget(out, "calibration", seconds) as budget:
        check = rules_check(plan["teacher_dir"])
        write(out / "rules-check.json", check)
        for depth in plan["teacher_depths"]:
            tasks = [(plan["teacher_dir"], depth, str(out / "calibration" / f"d{depth}" / str(seed)),
                seed, "calibration", "teacher", plan["cap"], budget.deadline, 0)
                for seed in plan["seeds"]["teacher_calibration"]]
            results = pool_episodes(tasks, plan["workers"], f"teacher_depth_{depth}")
            complete = [r for r in results if r.get("stop") in ("target", "terminal", "capped")]
            passed = len(complete) == 100 and sum(r["max_tile"] >= 2048 for r in complete) >= 95
            item = dict(depth=depth, completed=len(complete), successes=sum(r["max_tile"] >= 2048 for r in complete),
                passed=passed, games=results)
            depths.append(item)
            report = dict(passed=passed, selected_depth=depth if passed else None, depths=depths,
                teacher_manifest_sha256=plan["teacher_manifest_sha256"])
            write(out / "calibration.json", report)
            if passed or time.time() >= budget.deadline:
                return report
    return report


def selected_teacher(out, plan):
    report = json.loads((out / "calibration.json").read_text())
    if not report["passed"] or report["teacher_manifest_sha256"] != plan["teacher_manifest_sha256"]:
        raise ValueError("Teacher gate has not passed")
    # Verify the complete calibration evidence, not only its summary flag.
    selected = report["selected_depth"]
    manifest = json.loads((Path(plan["teacher_dir"]) / "manifest.json").read_text())
    games = [verify_episode(out / "calibration" / f"d{selected}" / str(seed),
                dict(seed=seed, split="calibration", source_policy="teacher", cap=plan["cap"],
                     teacher_depth=selected, teacher_dll_sha256=manifest["dll_sha256"]))[0]
             for seed in plan["seeds"]["teacher_calibration"]]
    if sum(g["stop"] == "target" for g in games) < 95:
        raise ValueError("Teacher gate evidence insufficient")
    return selected


def collect_teacher(out, split, policy, count, seconds):
    plan = load_plan(out)
    depth = selected_teacher(out, plan)
    seeds = plan["seeds"][f"{split}/{policy}"]
    if not 1 <= count <= len(seeds):
        raise ValueError("Requested count outside reserved pool")
    with Budget(out, "collection", seconds) as budget:
        tasks = [(plan["teacher_dir"], depth, str(out / "episodes" / split / policy / str(seed)),
            seed, split, policy, plan["cap"], budget.deadline, plan["perturb_probability"]) for seed in seeds[:count]]
        results = pool_episodes(tasks, plan["workers"], f"{split}_{policy}")
    return dict(games=len(results), completed=sum(r.get("stop") != "budget" for r in results))


def runtime_identity():
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in ("torch", "kev", "transformers", "peft", "tokenizers", "pydantic", "accelerate",
                 "kernels", "causal-conv1d", "flash-linear-attention", "fla-core", "triton", "triton-windows"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version, packages=packages)


def model_identity(base, checkpoint):
    from .feature_cache import frozen_inputs
    files = {name: digest(value[0]) for name, value in frozen_inputs(base, checkpoint).items()}
    files["head.pt"] = digest(checkpoint / "head.pt")
    from .native import PROMPT
    files["prompt"] = identity(PROMPT)
    files["native.py"] = digest(Path(__file__).with_name("native.py"))
    runtime = runtime_identity()
    return dict(files=files, sha256=identity(files), runtime=runtime, runtime_sha256=identity(runtime))


def collect_kev(out, split, policy, count, seconds, base, checkpoint):
    plan = load_plan(out)
    selected_teacher(out, plan)
    seeds = plan["seeds"][f"{split}/{policy}"]
    if not 1 <= count <= len(seeds):
        raise ValueError("Requested count outside reserved pool")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from . import native
    import torch
    from types import SimpleNamespace
    native.configure(SimpleNamespace(device="cuda", threads=2))
    model_id = model_identity(base, checkpoint)
    location = out / "episodes" / split / policy
    location.mkdir(parents=True, exist_ok=True)
    manifest_path = location / "model.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["sha256"] != model_id["sha256"] or old.get("runtime_sha256") != model_id["runtime_sha256"]:
            raise ValueError("Model fingerprint changed on resume")
    else:
        write(manifest_path, model_id)
    todo = []
    for seed in seeds[:count]:
        path = location / str(seed)
        if (path / "result.json").exists():
            verify_episode(path, dict(seed=seed, split=split, source_policy=policy, cap=plan["cap"],
                                     model_sha256=model_id["sha256"]))
        else:
            prepare_episode_directory(path)
            todo.append(seed)
    if not todo:
        return dict(completed=count, resumed=True)
    with Budget(out, "kev_collection", seconds) as budget:
        tok, model, _ = native.local_model(base, checkpoint, "cuda")
        fixtures = read(ROOT / "data/stock_scale/train.jsonl")
        # Evenly spaced existing training fixtures, never reserved development/final seeds.
        fixtures = [fixtures[i] for i in range(0, len(fixtures), 16)]
        features = [pair for i in range(0, len(fixtures), 8) for pair in native.hidden(tok, model, fixtures[i:i+8])]
        batch = 8
        try:
            parity = native.parity(tok, model, fixtures, features)
            parity["passed"] = True
        except RuntimeError as error:
            parity = dict(passed=False, reason=str(error), fallback="official_serial")
            batch = 1
        write(location / "batch-parity.json", dict(**parity, batch_size=batch, device="cuda", dtype="fp32"))
        completed = count - len(todo)
        started = time.perf_counter()
        steps = 0
        with torch.no_grad():
            for offset in range(0, len(todo), batch):
                games = []
                for seed in todo[offset:offset+batch]:
                    game = Game.seeded(seed)
                    game.seed, game.cap = seed, plan["cap"]
                    games.append((game, [], time.perf_counter()))
                while games:
                    if time.time() >= budget.deadline:
                        return dict(completed=completed, stop="budget")
                    rows = [dict(board=nested(g.state), valid_moves=legal(g.state)) for g, _, _ in games]
                    if batch == 8:
                        probabilities = [model.head(q, k).softmax(-1).cpu() for q, k in native.hidden(tok, model, rows)]
                    else:
                        probabilities = [model.probs(native.record(tok, model, rows[0]))[0].cpu()]
                    remaining = []
                    for (game, moves, begin), row, probability in zip(games, rows, probabilities, strict=True):
                        if not torch.isfinite(probability).all() or probability.numel() != len(row["valid_moves"]):
                            raise RuntimeError("Invalid Kev probabilities")
                        action = row["valid_moves"][int(probability.argmax())]
                        moves.append(transition(game, action, probabilities=dict(zip(row["valid_moves"], probability.tolist()))))
                        steps += 1
                        if stop_reason(game, game.cap):
                            path = location / str(game.seed)
                            path.mkdir(exist_ok=True)
                            finish_episode(path, game, moves, dict(split=split, source_policy=policy, cap=plan["cap"],
                                model_sha256=model_id["sha256"], batch_size=batch, device="cuda", dtype="fp32"), begin)
                            completed += 1
                        else:
                            remaining.append((game, moves, begin))
                    games = remaining
                print(json.dumps(dict(phase=f"{split}_{policy}", completed=completed, total=count,
                    steps=steps, elapsed_seconds=round(time.perf_counter()-started, 2))), flush=True)
        return dict(completed=completed, new_steps=steps, batch_size=batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "calibrate", "collect", "verify-episodes"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=Path(".cache/teacher-build-v2"))
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--policy", choices=POLICIES, default="teacher")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=7200)
    parser.add_argument("--base", type=Path, default=Path("assets/qwen-base"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    with (nullcontext() if args.command == "init" else RunLock(args.out)):
        result = dispatch(args)
    print(json.dumps(result, indent=2), flush=True)


def dispatch(args):
    if args.command == "init":
        result = initialize(args.out, args.teacher)
    elif args.command == "calibrate":
        result = calibrate(args.out, args.seconds)
        result = {key: value for key, value in result.items() if key != "depths"}
    elif args.command == "verify-episodes":
        paths = sorted((args.out / "episodes").glob("*/*/*/result.json"))
        for path in paths:
            verify_episode(path.parent)
        result = dict(verified_episodes=len(paths))
    elif args.policy in ("teacher", "perturbed"):
        result = collect_teacher(args.out, args.split, args.policy, args.count, args.seconds)
    else:
        checkpoint = args.checkpoint or (Path("assets/official-kev") if args.policy == "official"
                                       else Path("runs/bench-stock/01-cuda/checkpoint"))
        result = collect_kev(args.out, args.split, args.policy, args.count, args.seconds, args.base, checkpoint)
    return result


if __name__ == "__main__":
    main()

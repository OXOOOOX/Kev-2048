"""Crash-resilient logging for one deterministic 2048 gameplay episode.

The gameplay evaluator owns model inference; this module only validates the
policy output, advances the independent game rules, and records a replay that
can be verified without loading a model.  A partially written final JSONL line
is quarantined on recovery.  Any complete-line tampering is rejected.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import time
import uuid

from .data import digest, write
from .game import Game, legal, nested
from .preparation import stop_reason


_SCHEMA_VERSION = 1
_REQUIRED_METADATA = ("run_identity", "arm", "checkpoint_head_sha256", "split")


def _json_object(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON: {path}") from error


def _same_json(left, right):
    return left == right


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _validate_metadata(metadata):
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    value = dict(metadata)
    missing = [name for name in _REQUIRED_METADATA if name not in value]
    if missing:
        raise ValueError("Missing gameplay metadata: " + ", ".join(missing))
    if value["split"] != "gameplay_dev":
        raise ValueError("Gameplay episodes must use the reserved gameplay_dev split")
    for name in _REQUIRED_METADATA:
        if not isinstance(value[name], str) or not value[name]:
            raise ValueError(f"metadata[{name!r}] must be a nonempty string")
    # Fail before creating identity.json rather than creating a file that
    # cannot be reproduced by strict JSON later.
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("metadata must be JSON serializable") from error
    return value


def _policy_probabilities(options, probabilities):
    if not isinstance(probabilities, Mapping):
        raise ValueError("probabilities must be a mapping")
    # Dict insertion order is part of the replay contract.  It prevents an
    # evaluator from silently reordering equal-probability legal actions.
    if list(probabilities) != list(options):
        raise ValueError("probability keys must exactly match legal move order")
    values = []
    for action in options:
        value = _finite_number(probabilities[action], f"probabilities[{action!r}]")
        if value < 0 or value > 1:
            raise ValueError("probabilities must be in [0, 1]")
        values.append(value)
    if not values or abs(sum(values) - 1.0) > 1e-5:
        raise ValueError("probabilities must sum to 1 within 1e-5")
    return {action: value for action, value in zip(options, values, strict=True)}


def _chosen_action(options, probabilities):
    return options[max(range(len(options)), key=lambda index: probabilities[options[index]])]


def _backup_partial(path: Path, raw: bytes):
    backup = path / "incomplete" / uuid.uuid4().hex
    backup.mkdir(parents=True, exist_ok=False)
    (backup / "moves.jsonl").write_bytes(raw)
    return backup


def _read_recoverable_lines(path: Path, *, allow_repair=True):
    """Return complete JSON objects, quarantining one incomplete final line."""
    moves_path = path / "moves.jsonl"
    if not moves_path.exists():
        moves_path.write_bytes(b"")
        return []
    raw = moves_path.read_bytes()
    if not raw:
        return []
    pieces = raw.splitlines(keepends=True)
    if pieces and not pieces[-1].endswith((b"\n", b"\r")):
        if not allow_repair:
            raise ValueError("Incomplete final gameplay log line")
        _backup_partial(path, raw)
        complete = b"".join(pieces[:-1])
        moves_path.write_bytes(complete)
        pieces = pieces[:-1]
    rows = []
    for piece in pieces:
        if not piece.strip():
            raise ValueError("Blank line in complete gameplay log")
        try:
            rows.append(json.loads(piece.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid complete gameplay log line") from error
    return rows


class Episode:
    """A single resumable, policy-only gameplay episode.

    ``completed`` is a result dictionary after a finished episode, otherwise
    ``None``.  Constructing an existing episode replays all complete moves and
    restores the game RNG from the seed; it never loads a model.
    """

    def __init__(self, path, seed, metadata, cap=5000):
        self.path = Path(path)
        self.seed = seed
        self.cap = cap
        self.metadata = _validate_metadata(metadata)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("cap must be a positive integer")
        self.path.mkdir(parents=True, exist_ok=True)
        self.identity_path = self.path / "identity.json"
        self.moves_path = self.path / "moves.jsonl"
        expected_identity = dict(schema_version=_SCHEMA_VERSION, seed=seed, cap=cap, metadata=self.metadata)
        if self.identity_path.exists():
            actual_identity = _json_object(self.identity_path)
            if not _same_json(actual_identity, expected_identity):
                raise ValueError("Gameplay episode identity mismatch")
        else:
            if any(self.path.iterdir()):
                raise ValueError("Existing gameplay episode lacks identity.json")
            write(self.identity_path, expected_identity)
        self.game = Game.seeded(seed)
        self.game.seed, self.game.cap = seed, cap
        self._policy_seconds = 0.0
        self._wall_started = time.perf_counter()
        self._moves = []
        self.completed = None
        self._stopped = None
        if (self.path / "result.json").exists():
            # A completed result is immutable: do not repair or rewrite its
            # log, and verify its digest before exposing it to the caller.
            self.completed = self._verify_completed(_json_object(self.path / "result.json"), expected_identity)
            return
        rows = _read_recoverable_lines(self.path)
        for row in rows:
            self._replay_row(row)
            self._moves.append(row)
        if self._moves and self._moves[-1].get("stop"):
            self._stopped = self._moves[-1]["stop"]
        else:
            self._stopped = None

    def _validate_row(self, row, *, advance=True):
        if not isinstance(row, Mapping):
            raise ValueError("Gameplay log row must be an object")
        options = legal(self.game.state)
        before = nested(self.game.state)
        if row.get("seed") != self.seed or row.get("before") != before:
            raise ValueError("Gameplay row seed or board mismatch")
        if row.get("turn") != self.game.turn + 1 or row.get("legal_moves") != options:
            raise ValueError("Gameplay row turn or legal moves mismatch")
        probabilities = _policy_probabilities(options, row.get("probabilities"))
        action = row.get("action")
        if action not in options or action != _chosen_action(options, probabilities):
            raise ValueError("Gameplay action is not the legal probability argmax")
        inference_seconds = _finite_number(row.get("inference_seconds"), "inference_seconds")
        if inference_seconds < 0:
            raise ValueError("inference_seconds must be nonnegative")
        if not isinstance(row.get("cache_hit"), bool):
            raise ValueError("cache_hit must be boolean")
        if self._stopped:
            raise ValueError("Gameplay rows follow a stopped episode")
        if advance:
            gained, spawn = self.game.step(action)
            expected = dict(seed=self.seed, turn=self.game.turn, before=before,
                            after=nested(self.game.state), action=action, legal_moves=options,
                            gained=gained, spawn=spawn, score=self.game.score,
                            max_tile=max(self.game.state), action_values=None,
                            probabilities=probabilities,
                            inference_seconds=inference_seconds, cache_hit=row["cache_hit"],
                            stop=stop_reason(self.game, self.cap))
            if dict(row) != expected:
                raise ValueError("Gameplay transition or policy row mismatch")
            self._policy_seconds += inference_seconds
            self._stopped = expected["stop"]
        return probabilities

    def _replay_row(self, row):
        return self._validate_row(row, advance=True)

    def _verify_completed(self, result, expected_identity):
        if not isinstance(result, Mapping):
            raise ValueError("Completed gameplay result must be an object")
        for key, value in expected_identity["metadata"].items():
            if result.get(key) != value:
                raise ValueError("Completed gameplay identity mismatch")
        if any(result.get(key) != expected_identity[key] for key in ("seed", "cap")):
            raise ValueError("Completed gameplay seed/cap mismatch")
        if result.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("Unsupported gameplay result schema")
        if result.get("elapsed_seconds_kind") != "policy_inference_time":
            raise ValueError("Gameplay elapsed_seconds is not marked as policy time")
        if digest(self.moves_path) != result.get("moves_sha256"):
            raise ValueError("Completed gameplay moves digest mismatch")
        rows = _read_recoverable_lines(self.path, allow_repair=False)
        for row in rows:
            self._replay_row(row)
            self._moves.append(row)
        if not rows or not self._stopped:
            raise ValueError("Completed gameplay result has an incomplete log")
        expected = (self.game.turn, self.game.score, max(self.game.state), self._stopped)
        actual = (result.get("turn"), result.get("score"), result.get("max_tile"), result.get("stop"))
        if actual != expected:
            raise ValueError("Completed gameplay summary mismatch")
        if abs(float(result.get("policy_elapsed_seconds")) - self._policy_seconds) > 1e-9:
            raise ValueError("Completed gameplay policy time mismatch")
        if abs(float(result.get("elapsed_seconds")) - self._policy_seconds) > 1e-9:
            raise ValueError("Completed gameplay elapsed_seconds mismatch")
        return dict(result)

    def apply(self, action, probabilities, *, inference_seconds=0.0, cache_hit=False):
        if self.completed is not None:
            raise ValueError("Completed gameplay episode is immutable")
        options = legal(self.game.state)
        if self._stopped or stop_reason(self.game, self.cap):
            raise ValueError("Cannot apply an action after gameplay stop")
        normalized = _policy_probabilities(options, probabilities)
        if action not in options or action != _chosen_action(options, normalized):
            raise ValueError("Gameplay action is not the legal probability argmax")
        seconds = _finite_number(inference_seconds, "inference_seconds")
        if seconds < 0 or not isinstance(cache_hit, bool):
            raise ValueError("Invalid gameplay timing/cache fields")
        before = nested(self.game.state)
        gained, spawn = self.game.step(action)
        row = dict(seed=self.seed, turn=self.game.turn, before=before,
                   after=nested(self.game.state), action=action, legal_moves=options,
                   gained=gained, spawn=spawn, score=self.game.score,
                   max_tile=max(self.game.state), action_values=None,
                   probabilities=normalized, inference_seconds=seconds,
                   cache_hit=cache_hit, stop=stop_reason(self.game, self.cap))
        payload = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self.moves_path.open("ab") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self._moves.append(row)
        self._policy_seconds += seconds
        self._stopped = row["stop"]
        return dict(row)

    def finish(self):
        if self.completed is not None:
            return dict(self.completed)
        if not self._moves or not self._stopped:
            raise ValueError("Gameplay episode is not stopped")
        result = dict(self.metadata, schema_version=_SCHEMA_VERSION, seed=self.seed, cap=self.cap,
                      turn=self.game.turn, score=self.game.score, max_tile=max(self.game.state),
                      stop=self._stopped, moves_sha256=digest(self.moves_path),
                      elapsed_seconds=self._policy_seconds,
                      elapsed_seconds_kind="policy_inference_time",
                      policy_elapsed_seconds=self._policy_seconds,
                      wall_elapsed_seconds=time.perf_counter() - self._wall_started)
        write(self.path / "result.json", result)
        self.completed = dict(result)
        return dict(result)


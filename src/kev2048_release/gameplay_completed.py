"""Verify persisted completed runs without changing their inference fingerprint."""

import json
from pathlib import Path

from . import gameplay
from .gameplay_metrics import summarize
from .preparation import Budget, RunLock


def validate(out, resolved, protocol, results, report):
    """Normalize only JSON's integer dictionary keys before the locked verifier."""
    seeds = resolved["seeds"]
    if (set(results) != set(resolved["checkpoints"]) or len(seeds) != 100
            or any(len(rows) != 100 or {r["seed"] for r in rows} != set(seeds)
                   for rows in results.values())):
        raise ValueError("Completed gameplay requires 100 episodes per arm")
    expected = summarize(results, baseline="official")
    if report.get("summary") != json.loads(json.dumps(expected, allow_nan=False)):
        raise ValueError("Persisted gameplay summary differs from replayed episodes")
    # The old inference source is fingerprinted by completed runs. Preserve it,
    # and pass its verifier the already-checked summary in its in-memory form.
    gameplay.validate_completed(out, resolved, protocol, results, dict(report, summary=expected))


def run(config_path, out, resume=False, seconds=None):
    out = Path(out).resolve()
    report_path = out / "result.json"
    if not resume or not report_path.is_file():
        return gameplay.run(config_path, out, resume, seconds)
    if json.loads(report_path.read_text(encoding="utf-8")).get("status") != "completed":
        return gameplay.run(config_path, out, resume, seconds)
    config = gameplay.load_config(config_path)
    limit = config["max_runtime_seconds"] if seconds is None else seconds
    if type(limit) is not int or limit < 1:
        raise ValueError("Runtime seconds must be a positive integer")
    with RunLock(out), Budget(Path(config["preparation"]), "gameplay_completed_verification", limit) as budget:
        events = gameplay.Events(out)
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("status") != "completed":
                raise ValueError("Completed gameplay report changed while acquiring its lock")
            resolved, _, _ = gameplay.resolve_inputs(config, out, resume=True)
            gameplay.check_deadline(budget.deadline)
            results = gameplay.collect_results(out, resolved)
            protocol = json.loads((out / "inference-plan.json").read_text(encoding="utf-8"))
            validate(out, resolved, protocol, results, report)
            gameplay.check_deadline(budget.deadline)
            events.emit("completed", status="completed", resumed=True, games=300,
                        verification="persisted_json_summary")
            return report
        except BaseException as error:
            events.emit("verification_error", status="error", error_type=type(error).__name__,
                        message=str(error)[:500])
            raise

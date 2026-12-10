"""Build and verify a minimal POSIX transfer bundle for Google Colab + Google Drive."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

DEFAULT_INIT_CKPT = "runs/v31-polish-mps-fp32-20261209/checkpoints/iter-003"
DEFAULT_RESERVOIR = "runs/v31-polish-mps-fp32-20261209/states/high_tile_reservoir.jsonl"
DEFAULT_CHAMP_REP150 = "runs/v31-polish-mps-fp32-20261209/games_rep150"
DEFAULT_OUT = ".local/kev2048-colab-bundle-v31-20261210.tar.gz"

REQUIRED_PLAN_FILES = (
    "runs/preparation-20261123/plan.json",
    "runs/preparation-20261123/plan-lock.json",
)

HISTORICAL_REP150_DIRS = (
    "runs/p1-rl-grpo-v2-20261202/games_rep150",
    "runs/rl-iter4-rep150-20261129/games_fresh50",
    "runs/rl-iter4-rep150-20261129/games_blind50",
    "runs/rl-grpo-blind-20261127/games_blind50",
    "runs/dagger-bl-r2-20261126/games_fresh50",
    "runs/aux-prethink-r2-20261127/games_blind50",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_safe_rel(root_resolved: Path, target: Path) -> Path:
    """Ensure target lives inside root, has no symlinks, and never touches final_test."""
    candidate = target if target.is_absolute() else (root_resolved / target)
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlink in bundle: {candidate}")
    resolved = candidate.resolve()
    try:
        rel = resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes repository root: {target}") from exc

    cur = root_resolved
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink component in bundle: {cur}")

    posix_rel = rel.as_posix()
    if "final_test" in posix_rel.lower():
        raise ValueError(f"Refusing final_test path in bundle: {posix_rel}")
    return rel


def _verify_plan_lock(root_resolved: Path) -> None:
    plan_path = root_resolved / "runs/preparation-20261123/plan.json"
    lock_path = root_resolved / "runs/preparation-20261123/plan-lock.json"
    if not plan_path.is_file() or not lock_path.is_file():
        raise FileNotFoundError("Missing plan.json or plan-lock.json under runs/preparation-20261123")
    lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = lock_obj.get("plan_sha256")
    actual = _sha256_file(plan_path)
    if not isinstance(expected, str) or expected != actual:
        raise ValueError(f"plan-lock.json mismatch: expected {expected!r}, got {actual!r}")


def _collect_files(
    root_resolved: Path,
    *,
    init_ckpt: str,
    reservoir: str | None,
    champ_rep150: str | None,
) -> tuple[list[tuple[Path, str]], str]:
    init_rel = _assert_safe_rel(root_resolved, Path(init_ckpt))
    init_dir = root_resolved / init_rel
    if not init_dir.is_dir():
        raise FileNotFoundError(f"Missing init checkpoint directory: {init_dir}")

    items: dict[str, Path] = {}

    def add_file(path_spec: str | Path) -> None:
        rel = _assert_safe_rel(root_resolved, Path(path_spec))
        full = root_resolved / rel
        if not full.is_file():
            raise FileNotFoundError(f"Required bundle file missing: {full}")
        items[rel.as_posix()] = full

    def add_dir(dir_spec: str | Path) -> None:
        base_rel = _assert_safe_rel(root_resolved, Path(dir_spec))
        base_full = root_resolved / base_rel
        if not base_full.is_dir():
            raise FileNotFoundError(f"Required bundle directory missing: {base_full}")
        for entry in sorted(base_full.rglob("*")):
            if entry.is_symlink():
                raise ValueError(f"Refusing symlink in bundle: {entry}")
            if entry.is_dir():
                continue
            rel = _assert_safe_rel(root_resolved, entry)
            items[rel.as_posix()] = root_resolved / rel

    for rel_file in REQUIRED_PLAN_FILES:
        add_file(rel_file)
    add_dir(init_rel)

    if reservoir:
        res_rel = _assert_safe_rel(root_resolved, Path(reservoir))
        if (root_resolved / res_rel).is_file():
            add_file(res_rel)

    if champ_rep150:
        champ_rel = _assert_safe_rel(root_resolved, Path(champ_rep150))
        if (root_resolved / champ_rel).is_dir():
            add_dir(champ_rel)

    for hist_dir in HISTORICAL_REP150_DIRS:
        add_dir(hist_dir)

    ordered = [(items[k], k) for k in sorted(items)]
    return ordered, init_rel.as_posix()


def build_bundle(
    *,
    root: Path,
    out: Path,
    init_ckpt: str = DEFAULT_INIT_CKPT,
    reservoir: str | None = DEFAULT_RESERVOIR,
    champ_rep150: str | None = DEFAULT_CHAMP_REP150,
) -> dict:
    """Create a compressed tar.gz bundle + LF-only .sha256 manifest in `.local/`."""
    root_resolved = Path(root).resolve()
    out_resolved = Path(out).resolve()
    _verify_plan_lock(root_resolved)

    ordered_files, init_posix = _collect_files(
        root_resolved,
        init_ckpt=init_ckpt,
        reservoir=reservoir,
        champ_rep150=champ_rep150,
    )

    file_hashes = {posix_rel: _sha256_file(src_path) for src_path, posix_rel in ordered_files}
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "init_ckpt": init_posix,
        "file_count": len(file_hashes),
        "files": file_hashes,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_resolved.with_name(f"{out_resolved.name}.tmp")
    try:
        with tarfile.open(tmp_out, "w:gz") as tf:
            for src_path, posix_rel in ordered_files:
                info = tf.gettarinfo(str(src_path), arcname=posix_rel)
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with src_path.open("rb") as f:
                    tf.addfile(info, f)

            minfo = tarfile.TarInfo(name="BUNDLE-SHA256.json")
            minfo.size = len(manifest_bytes)
            minfo.mode = 0o644
            minfo.mtime = int(datetime.now(timezone.utc).timestamp())
            minfo.uid = 0
            minfo.gid = 0
            tf.addfile(minfo, io.BytesIO(manifest_bytes))

        tmp_out.replace(out_resolved)
    finally:
        tmp_out.unlink(missing_ok=True)

    archive_sha = _sha256_file(out_resolved)
    sha_path = out_resolved.with_name(out_resolved.name + ".sha256")
    with sha_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"{archive_sha}  {out_resolved.name}\n")

    return {
        "archive": str(out_resolved),
        "sha256_file": str(sha_path),
        "archive_sha256": archive_sha,
        "size_bytes": out_resolved.stat().st_size,
        "file_count": len(file_hashes),
        "init_ckpt": init_posix,
    }


def verify_bundle(archive: Path) -> dict:
    """Verify companion .sha256 (if present) and every member hash inside BUNDLE-SHA256.json in memory."""
    archive_path = Path(archive).resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    actual_archive_sha = _sha256_file(archive_path)
    sha_path = archive_path.with_name(archive_path.name + ".sha256")
    if sha_path.is_file():
        raw_line = sha_path.read_bytes()
        if b"\r" in raw_line:
            raise ValueError(f"Companion .sha256 contains CR characters: {sha_path}")
        parts = raw_line.decode("utf-8").strip().split()
        if not parts or parts[0] != actual_archive_sha:
            raise ValueError(
                f"Archive SHA-256 mismatch against {sha_path}: expected {parts[0] if parts else None}, got {actual_archive_sha}"
            )

    manifest: dict | None = None
    actual_hashes: dict[str, str] = {}
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            name = member.name.lstrip("./")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing link member in archive: {member.name}")
            if ".." in Path(name).parts or name.startswith("/"):
                raise ValueError(f"Unsafe archive member path: {member.name}")
            if "final_test" in name.lower():
                raise ValueError(f"Refusing final_test archive member: {member.name}")
            if not member.isfile():
                continue
            stream = tf.extractfile(member)
            if stream is None:
                raise ValueError(f"Could not read archive member: {member.name}")
            data = stream.read()
            if name == "BUNDLE-SHA256.json":
                manifest = json.loads(data.decode("utf-8"))
            else:
                if name in actual_hashes:
                    raise ValueError(f"Duplicate archive member: {name}")
                actual_hashes[name] = _sha256_bytes(data)

    if manifest is None:
        raise ValueError("Missing BUNDLE-SHA256.json in archive")
    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict):
        raise ValueError("Invalid BUNDLE-SHA256.json: missing files mapping")
    if manifest.get("file_count") != len(expected_files):
        raise ValueError("Invalid BUNDLE-SHA256.json: file_count mismatch")
    if set(actual_hashes) != set(expected_files):
        missing = sorted(set(expected_files) - set(actual_hashes))
        extra = sorted(set(actual_hashes) - set(expected_files))
        raise ValueError(f"Archive member set mismatch (missing={missing[:5]}, extra={extra[:5]})")
    mismatched = [k for k, v in expected_files.items() if actual_hashes[k] != v]
    if mismatched:
        raise ValueError(f"Archive file digest mismatch for {len(mismatched)} files: {mismatched[:5]}")

    return {
        "archive": str(archive_path),
        "archive_sha256": actual_archive_sha,
        "file_count": len(actual_hashes),
        "init_ckpt": manifest.get("init_ckpt"),
        "verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    p.add_argument("--init-ckpt", type=str, default=DEFAULT_INIT_CKPT)
    p.add_argument("--reservoir", type=str, default=DEFAULT_RESERVOIR)
    p.add_argument("--champ-rep150", type=str, default=DEFAULT_CHAMP_REP150)
    p.add_argument("--verify", type=Path, default=None, help="Verify an existing .tar.gz bundle instead of creating one")
    args = p.parse_args(argv)

    if args.verify is not None:
        verify_target = args.verify if args.verify.is_absolute() else (args.root / args.verify)
        info = verify_bundle(verify_target)
    else:
        out_path = args.out if args.out.is_absolute() else (args.root / args.out)
        info = build_bundle(
            root=args.root,
            out=out_path,
            init_ckpt=args.init_ckpt,
            reservoir=args.reservoir,
            champ_rep150=args.champ_rep150,
        )
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

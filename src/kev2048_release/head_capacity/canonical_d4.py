"""D4 dihedral group symmetries and deterministic Bottom-Left (BL) canonicalization for 2048."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

from ..artifacts import identity
from ..game import DIRS as GAME_DIRS, legal, nested

DIRECTIONS: tuple[str, ...] = ("up", "down", "left", "right")
BL_SNAKE_COORDS: tuple[tuple[int, int], ...] = (
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
    (2, 3),
    (2, 2),
    (2, 1),
    (2, 0),
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (0, 3),
    (0, 2),
    (0, 1),
    (0, 0),
)

_ROT_CW = {"up": "right", "right": "down", "down": "left", "left": "up"}
_HFLIP = {"up": "up", "down": "down", "left": "right", "right": "left"}


def _rot90_cw(board: list[list[int]]) -> list[list[int]]:
    return [[int(board[3 - c][r]) for c in range(4)] for r in range(4)]


def _hflip(board: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in board]


def transform_board(board: list[list[int]], tid: int) -> list[list[int]]:
    """Apply D4 transform tid in 0..7 (k = tid % 4 CW rotations, then hflip if tid >= 4)."""
    if not (0 <= tid < 8):
        raise ValueError(f"Invalid D4 transform id: {tid}")
    out = [[int(v) for v in row] for row in board]
    for _ in range(tid % 4):
        out = _rot90_cw(out)
    if tid >= 4:
        out = _hflip(out)
    return out


def _forward_action_map(tid: int) -> dict[str, str]:
    m = {d: d for d in DIRECTIONS}
    for _ in range(tid % 4):
        m = {d: _ROT_CW[v] for d, v in m.items()}
    if tid >= 4:
        m = {d: _HFLIP[v] for d, v in m.items()}
    return m


ACTION_FWD: tuple[dict[str, str], ...] = tuple(_forward_action_map(t) for t in range(8))
ACTION_INV: tuple[dict[str, str], ...] = tuple({v: k for k, v in ACTION_FWD[t].items()} for t in range(8))


def _compute_inverse_tids() -> tuple[int, ...]:
    probe = [[4 * r + c for c in range(4)] for r in range(4)]
    inv = []
    for t in range(8):
        tb = transform_board(probe, t)
        matches = [u for u in range(8) if transform_board(tb, u) == probe]
        if len(matches) != 1:
            raise RuntimeError(f"D4 inverse failure for tid={t}: {matches}")
        inv.append(matches[0])
    return tuple(inv)


INVERSE_TID: tuple[int, ...] = _compute_inverse_tids()


def transform_action(action: str, tid: int) -> str:
    return ACTION_FWD[tid][action]


def inverse_action(canon_action: str, tid: int) -> str:
    return ACTION_INV[tid][canon_action]


def canonicalize_board_bl(board: list[list[int]]) -> tuple[list[list[int]], int]:
    """Deterministically map any 4x4 board via D4 so the max tile & heavy chain sit at BL (3,0)->(3,1)."""
    max_val = max(int(v) for row in board for v in row)
    best_tid = 0
    best_board = transform_board(board, 0)
    best_key: tuple[Any, ...] | None = None

    for tid in range(8):
        tb = best_board if tid == 0 else transform_board(board, tid)
        key = (
            1 if tb[3][0] == max_val else 0,
            1 if tb[3][1] == max_val else 0,
            1 if tb[2][1] == max_val else 0,
            tuple(tb[r][c] for r, c in BL_SNAKE_COORDS),
            -tid,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_tid = tid
            best_board = tb

    return best_board, best_tid


def canonicalize_row_bl(row: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a dataset/eval JSONL row to Bottom-Left frame while preserving teacher labels & gaps."""
    out = deepcopy(row)
    orig_board = [[int(v) for v in line] for line in row["board"]]
    canon_board, tid = canonicalize_board_bl(orig_board)

    orig_valid = set(row["valid_moves"])
    new_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_valid]
    expected_legal = list(legal(tuple(v for line in canon_board for v in line)))
    if new_valid != expected_legal:
        raise ValueError(
            f"Canonical legal move mismatch on row {row.get('row_id')}: {new_valid} vs {expected_legal}"
        )

    out["board"] = canon_board
    out["d4_transform_id"] = tid
    if "board_sha256" in row:
        out["orig_board_sha256"] = row["board_sha256"]
    out["board_sha256"] = identity({"board": canon_board})
    out["valid_moves"] = new_valid
    out["action_values"] = {
        transform_action(m, tid): float(v) for m, v in row["action_values"].items()
    }
    if "action" in row:
        out["action"] = transform_action(row["action"], tid)
    best_set = set(row["best_actions"])
    out["best_actions"] = [d for d in new_valid if inverse_action(d, tid) in best_set]
    if "source_action" in row and row["source_action"] in GAME_DIRS:
        out["source_action"] = transform_action(row["source_action"], tid)
    return out


def predict_canonical_bl_batch(
    reloaded,
    boards: list[list[list[int]]],
    valid_moves_list: list[list[str]],
    *,
    batch_size: int = 30,
    amp_bf16: bool = False,
) -> list[dict[str, Any]]:
    """Run single-forward-pass (0 search) inference on BL-canonicalized boards and inverse-map to original moves."""
    if len(boards) != len(valid_moves_list):
        raise ValueError("boards and valid_moves_list length mismatch")
    if not boards:
        return []

    canon_rows: list[dict[str, Any]] = []
    meta_list: list[tuple[int, list[str], list[str]]] = []
    for board, orig_valid in zip(boards, valid_moves_list, strict=True):
        canon_board, tid = canonicalize_board_bl(board)
        orig_set = set(orig_valid)
        canon_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
        canon_rows.append({"board": canon_board, "valid_moves": canon_valid})
        meta_list.append((tid, list(orig_valid), canon_valid))

    raw_preds = reloaded.predict_rows(canon_rows, batch_size=batch_size, amp_bf16=amp_bf16)
    results: list[dict[str, Any]] = []
    for pred, (tid, orig_valid, canon_valid) in zip(raw_preds, meta_list, strict=True):
        canon_probs = list(pred["probabilities"])
        prob_by_canon = dict(zip(canon_valid, canon_probs, strict=True))
        orig_probs = [float(prob_by_canon[transform_action(m, tid)]) for m in orig_valid]
        raw_chosen_canon = str(pred["predicted"])
        raw_chosen_orig = inverse_action(raw_chosen_canon, tid)
        max_orig_prob = max(orig_probs)
        if raw_chosen_orig not in orig_valid or not math.isclose(
            orig_probs[orig_valid.index(raw_chosen_orig)], max_orig_prob, rel_tol=0.0, abs_tol=1e-12
        ):
            raise RuntimeError(
                f"Inverse action mismatch: chosen={raw_chosen_orig}, max_p={max_orig_prob}, orig_valid={orig_valid}"
            )
        chosen_orig = orig_valid[max(range(len(orig_probs)), key=orig_probs.__getitem__)]
        chosen_canon = transform_action(chosen_orig, tid)
        results.append(
            {
                "predicted": chosen_orig,
                "probabilities": orig_probs,
                "d4_transform_id": tid,
                "canon_predicted": chosen_canon,
                "canon_valid_moves": canon_valid,
                "canon_probabilities": canon_probs,
            }
        )
    return results


def predict_canonical_bl(reloaded, board: list[list[int]], valid_moves: list[str]) -> dict[str, Any]:
    """Convenience single-board wrapper around predict_canonical_bl_batch."""
    return predict_canonical_bl_batch(reloaded, [board], [valid_moves], batch_size=1)[0]


def board_corner_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute max-tile corner placement and best_action direction distribution for a dataset split."""
    corners = {"TL": 0, "TR": 0, "BL": 0, "BR": 0, "non_corner": 0}
    action_counts = {d: 0 for d in DIRECTIONS}
    for row in rows:
        b = row["board"]
        mx = max(int(v) for line in b for v in line)
        if b[0][0] == mx:
            corners["TL"] += 1
        elif b[0][3] == mx:
            corners["TR"] += 1
        elif b[3][0] == mx:
            corners["BL"] += 1
        elif b[3][3] == mx:
            corners["BR"] += 1
        else:
            corners["non_corner"] += 1
        act = row.get("action")
        if act in action_counts:
            action_counts[act] += 1
    n = max(len(rows), 1)
    return {
        "n_rows": len(rows),
        "corner_counts": corners,
        "corner_pct": {k: round(100.0 * v / n, 2) for k, v in corners.items()},
        "action_counts": action_counts,
        "action_pct": {k: round(100.0 * v / n, 2) for k, v in action_counts.items()},
    }

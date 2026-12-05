"""Embed the completed 2k evaluation in the two standalone workbench pages."""

import base64
import hashlib
import json
import re
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs" / "gameplay-dev-head2000-20261123"
DIRECTIONS = ("up", "down", "left", "right")
# Tile exponents (two per byte), direction, spawn cell, score, legal probabilities.
FRAME = struct.Struct("<8sBBI4f")
ARCHIVE = re.compile(rb'(<script type="application/json" id="seed-archive">).*?(</script>)', re.S)
CATALOG = re.compile(rb'(<script type="application/json" id="evaluation-catalog">).*?(</script>)', re.S)
RECORDS = re.compile(rb'<script type="application/json" id="records">(.*?)</script>', re.S)


def pack_model(directory, seed, model_id):
    result = json.loads((directory / "result.json").read_bytes())
    moves = (directory / "moves.jsonl").read_bytes()
    if result["seed"] != seed or result["arm"] != model_id or result["moves_sha256"] != hashlib.sha256(moves).hexdigest():
        raise ValueError(f"Evaluation identity or trace digest mismatch in {directory}")

    packed = bytearray()
    opening = board = None
    milestones = {}
    score = 0
    for turn, line in enumerate(moves.splitlines(), 1):
        move = json.loads(line)
        if board is None:
            opening = board = move["before"]
        if move["seed"] != seed or move["turn"] != turn or board != move["before"] or score + move["gained"] != move["score"]:
            raise ValueError(f"Discontinuous trace in {directory} at turn {turn}")
        board, score = move["after"], move["score"]
        row, col, spawned = move["spawn"]
        if board[row][col] != spawned:
            raise ValueError(f"Spawn mismatch in {directory} at turn {turn}")
        cells = [tile for row_cells in board for tile in row_cells]
        exponents = [tile.bit_length() - 1 if tile else 0 for tile in cells]
        if len(cells) != 16 or any(((1 << e) if e else 0) != tile or e > 15 for tile, e in zip(cells, exponents)):
            raise ValueError(f"Unsupported board in {directory} at turn {turn}")
        tiles = bytes((a << 4) | b for a, b in zip(exponents[::2], exponents[1::2]))
        probabilities = [move["probabilities"].get(direction, -1) for direction in DIRECTIONS]
        frame = FRAME.pack(tiles, DIRECTIONS.index(move["action"]), 4 * row + col, score, *probabilities)
        if tuple(probabilities) != FRAME.unpack(frame)[4:]:
            raise ValueError(f"Probability precision mismatch in {directory} at turn {turn}")
        packed.extend(frame)
        maximum = max(cells)
        for target in (512, 1024, 2048):
            if maximum >= target:
                milestones.setdefault(target, turn)
    if (not packed or result["stop"] != "terminal" or result["turn"] != len(packed) // FRAME.size
            or result["score"] != score or result["max_tile"] != max(max(row) for row in board)):
        raise ValueError(f"Terminal summary mismatch in {directory}")
    model = {"id": model_id, "opening": opening, "moves": base64.b64encode(packed).decode("ascii")}
    summary = {"seed": seed, "arm": model_id, "turns": result["turn"], "score": score,
               "max_tile": result["max_tile"], "milestones": milestones}
    return model, summary


def collect(run):
    config = json.loads((run / "resolved-config.json").read_bytes())
    completed = {}
    for line in (run / "progress.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        if event["phase"] == "episode_completed":
            completed.setdefault((event["seed"], event["arm"]), event)
    archive, catalog = {}, []
    for seed in config["seeds"]:
        models, milestones = [], []
        for model_id in config["checkpoints"]:
            model, summary = pack_model(run / model_id / str(seed), seed, model_id)
            event = completed.get((seed, model_id))
            if event is None or any(event[key] != summary[key] for key in ("score", "turns", "max_tile")):
                raise ValueError(f"Completion log and result disagree for {model_id}/{seed}")
            catalog.append({**summary, "time": event["timestamp"]})
            models.append(model)
            first_512 = summary["milestones"].get(512)
            if first_512 is not None:
                milestones.append((first_512, model_id))
        first_512, focus = min(milestones, default=(None, models[0]["id"]))
        archive[seed] = {"models": models, "focus": focus, "milestoneTurn": first_512}
    return archive, catalog


def embed(page, archive, catalog):
    original = page.read_bytes()
    records = json.loads(RECORDS.search(original)[1])
    featured = {item["seed"] for item in records["seeds"]}
    if not featured <= archive.keys() or len(archive) != records["evaluation"]["seeds"]:
        raise ValueError(f"Snapshot and evaluation seeds disagree for {page}")
    others = {seed: item for seed, item in archive.items() if seed not in featured}
    payload = json.dumps(others, separators=(",", ":")).encode("ascii")
    updated, count = ARCHIVE.subn(lambda match: match[1] + payload + match[2], original)
    if count != 1:
        raise ValueError(f"Expected one seed archive in {page}")
    if page.name == "replay.html":
        payload = json.dumps(catalog, separators=(",", ":")).encode("ascii")
        updated, count = CATALOG.subn(lambda match: match[1] + payload + match[2], updated)
        if count != 1:
            raise ValueError(f"Expected one evaluation catalog in {page}")
    if original == updated:
        return
    with NamedTemporaryFile(dir=page.parent, delete=False) as staged:
        temp = Path(staged.name)
        try:
            staged.write(updated)
            staged.close()
            if page.read_bytes() != original:
                raise RuntimeError(f"{page} changed while rebuilding its archive")
            temp.replace(page)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    seeds, catalog = collect(RUN)
    for name in ("console-preview.html", "replay.html"):
        embed(HERE / name, seeds, catalog)
    print(f"Embedded {len(seeds)} seeds and {sum(len(seed['models']) for seed in seeds.values())} games.")

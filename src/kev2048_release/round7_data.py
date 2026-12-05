"""Build nested training panels from the original master and sealed training rollouts."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from . import correction_data, prepared_data
from .data import digest, read, write
from .game import d4, flatten, legal, slide
from .preparation import ROOT, RunLock, identity, load_plan


SIZES = (1000, 2000, 4000, 6000, 8000)
TILES = (64, 128)
PER_TILE_PER_BLOCK = 4
CONTROLS_PER_BLOCK = {"early": 296, "middle": 296, "late": 400}
SOURCES_PER_BLOCK = {"teacher": 400, "official": 196, "stock": 196, "perturbed": 200}
REPLACED_SOURCES = ("official", "stock")
PLY_SPACING = 5
TILE_GAME_CAP = 3
ORDER_SEED = 96729100


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _source_inputs(preparation, source_data, correction):
    plan = load_plan(preparation)
    source_manifest = _json(source_data / "manifest.json")
    if source_manifest["status"] != "ready" or not prepared_data.verify_dataset(source_data, preparation)["passed"]:
        raise ValueError("Round 7 requires the verified original board master and development set")
    master, dev, baseline = (read(source_data / name) for name in ("train.jsonl", "dev.jsonl", "train-2000.jsonl"))
    if (len(master), len(dev), len(baseline)) != (8000, 2000, 2000):
        raise ValueError("Unexpected original board split sizes")

    context = _json(correction / "collection-config.json")
    report = _json(correction / "result.json")
    parent_result_path = correction.parent / "result.json"
    parent = _json(parent_result_path)
    if (parent["status"] != "completed" or parent["data"] != report
            or parent["artifacts"].get(str(Path(correction.name) / "result.json")) != digest(correction / "result.json")
            or report["status"] != "completed" or context["purpose"] != "training_only"
            or context["preparation_plan_sha256"] != digest(preparation / "plan.json")
            or (context["master_sha256"], context["dev_sha256"], context["baseline_sha256"])
               != (identity(master), identity(dev), identity(baseline))
            or context["teacher_depth"] != 3 or context["minimum_normalized_regret"] != .5
            or context["raw_regret_cutoffs"] != correction_data._thresholds(master)):
        raise ValueError("Round 5 correction data does not match its completed report, master or teacher")
    episodes = correction_data._read_episodes(correction, context)
    seeds = {episode["result"]["seed"] for episode in episodes}
    forbidden = {seed for group in plan["seeds"].values() for seed in group}
    forbidden.update(row["episode_seed"] for row in master + dev)
    historical = [ROOT / "data" / "stock_scale" / name for name in ("train.jsonl", "dev.jsonl")]
    forbidden.update(row["episode_seed"] for path in historical for row in read(path))
    if len(episodes) != 28 or len(seeds) != 28 or seeds & forbidden or len(plan["seeds"]["final_test"]) != 500:
        raise ValueError("Expected 28 distinct training-only games and a sealed 500-seed final split")
    correction_data._verify_rows(correction, context, plan, master, baseline, dev, episodes, report)

    teacher_dir = Path(plan["teacher_dir"])
    source_files = [
        preparation / "plan.json", preparation / "plan-lock.json", preparation / "calibration.json",
        teacher_dir / "manifest.json", teacher_dir / "teacher.dll", parent_result_path,
        source_data / "manifest.json", *(source_data / name for name in source_manifest["files"]),
        correction / "collection-config.json", correction / "result.json",
        *(correction / name for name in report["artifacts"]), *historical,
    ]
    for episode in episodes:
        source_files.extend((episode["path"] / "moves.jsonl", episode["path"] / "result.json"))
    inputs = dict(
        schema_version=1, preparation=str(preparation), source_data=str(source_data), correction_data=str(correction),
        master_file=str(source_data / "train.jsonl"), dev_file=str(source_data / "dev.jsonl"),
        training_seeds=sorted(seeds), final_test_seed_list_sha256=identity(plan["seeds"]["final_test"]),
        files={str(path): digest(path) for path in source_files},
        implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in
            ("round7_data.py", "correction_data.py", "prepared_data.py", "preparation.py", "teacher.py", "game.py")},
    )
    old = read(correction / "new-boards.jsonl")
    return inputs, master, dev, episodes, plan, context, old


def _board_patterns(rows):
    groups = defaultdict(list)
    opposite = {frozenset(("up", "down")), frozenset(("left", "right"))}
    corners = (0, 3, 12, 15)
    for row in rows:
        board = flatten(row["board"])
        actual, best = row["source_action"], row["action"]
        played, _ = slide(board, actual)
        choice, _ = slide(board, best)
        size = row["max_tile"]
        groups["actual_to_teacher", f"{actual}->{best}"].append(row)
        relation = "opposite" if frozenset((actual, best)) in opposite else "orthogonal"
        groups["direction_relation", relation].append(row)
        effects = {
            "teacher_opens_more_cells": choice.count(0) > played.count(0),
            "teacher_leaves_more_legal_moves": len(legal(choice)) > len(legal(played)),
            "teacher_merges_largest": max(choice) > size >= max(played),
            "teacher_keeps_largest_in_corner": (
                any(board[i] == size for i in corners) and any(choice[i] >= size for i in corners)
                and all(played[i] < size for i in corners)),
        }
        for effect, occurs in effects.items():
            if occurs:
                groups["slide_effect", effect].append(row)
    summary = defaultdict(dict)
    for (kind, name), boards in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        summary[kind][name] = dict(rows=len(boards), independent_games=len({r["episode_seed"] for r in boards}))
    return dict(summary)


def _scan(master, dev, episodes, plan, context, published):
    blocked = correction_data._blocked(master, dev)
    used = set()
    old = {(r["episode_seed"], r["ply"]): r for r in published}
    labeler = correction_data._Labels(plan, context)
    high = []
    actual_games = defaultdict(set)
    tile_counts = {tile: Counter(actual=0, original_or_historical=0, published_labels=0,
                                labels_recomputed=0, high_d4_duplicates=0) for tile in TILES}
    for episode in episodes:
        seed = episode["result"]["seed"]
        for move in episode["rows"]:
            board = flatten(move["before"])
            tile = max(board)
            if tile not in TILES or len(move["legal_moves"]) < 2:
                continue
            counts = tile_counts[tile]
            counts["actual"] += 1
            actual_games[tile].add(seed)
            key = d4(board)
            if key in blocked:
                counts["original_or_historical"] += 1
                continue
            old_row = old.get((seed, move["turn"] - 1))
            row = old_row if old_row is not None else prepared_data._candidate(episode, move, labeler, plan)
            counts["published_labels" if old_row is not None else "labels_recomputed"] += 1
            if not correction_data._high(row, context["raw_regret_cutoffs"]):
                continue
            if key in used:
                counts["high_d4_duplicates"] += 1
                continue
            high.append(row)
            used.add(key)

    summary = {}
    for tile in TILES:
        group = [row for row in high if row["max_tile"] == tile]
        if not group:
            raise ValueError(f"No disjoint high-cost training errors for tile {tile}")
        summary[str(tile)] = dict(
            **tile_counts[tile], actual_independent_games=len(actual_games[tile]), high_cost_rows=len(group),
            high_cost_independent_games=len({r["episode_seed"] for r in group}),
            median_normalized_cost=median(r["normalized_teacher_regret"] for r in group),
            median_raw_cost=median(r["teacher_regret"] for r in group), patterns=_board_patterns(group),
        )
    return high, summary


def _select_independent(high, count_per_tile):
    used_plies = defaultdict(list)
    selected = {}
    # 128 has fewer eligible independent games; reserve its spaced rows first.
    for tile in reversed(TILES):
        group = [(i, r) for i, r in enumerate(high) if r["max_tile"] == tile]
        counts = Counter()
        chosen = []
        for _ in range(count_per_tile):
            eligible = [(i, r) for i, r in group
                        if counts[r["episode_seed"]] < TILE_GAME_CAP
                        and all(abs(r["ply"] - ply) >= PLY_SPACING for ply in used_plies[r["episode_seed"]])]
            if not eligible:
                raise ValueError(f"Tile {tile} cannot meet the fixed spaced correction quota")
            i, row = min(eligible, key=lambda pair: (
                counts[pair[1]["episode_seed"]], -pair[1]["teacher_regret"], -pair[1]["normalized_teacher_regret"],
                pair[1]["episode_seed"], pair[1]["ply"]))
            seed = row["episode_seed"]
            used_plies[seed].append(row["ply"])
            counts[seed] += 1
            chosen.append(i)
        selected[tile] = chosen
    return [i for tile in TILES for i in selected[tile]]


def _rank(source, index):
    return identity([ORDER_SEED, source, index])


def _replace(master, independent, selected):
    groups = defaultdict(list)
    for index, row in enumerate(master):
        key = row["stage"], row["max_tile"], row["source_policy"]
        groups[key].append(index)
    for indices in groups.values():
        indices.sort(key=lambda index: _rank("master", index))
    by_tile = Counter()
    replacements = []
    for index, (row, diagnostic_index) in enumerate(zip(independent, selected, strict=True)):
        tile = row["max_tile"]
        source = REPLACED_SOURCES[by_tile[tile] % len(REPLACED_SOURCES)]
        by_tile[tile] += 1
        master_index = groups[row["stage"], tile, source].pop()
        removed = master[master_index]
        replacements.append(dict(
            independent_index=index, diagnostic_index=diagnostic_index, stage=row["stage"], max_tile=tile,
            episode_seed=row["episode_seed"], ply=row["ply"], trace_rel=row["trace_rel"],
            trace_sha256=row["trace_sha256"], values_sha256=row["teacher_identity"]["values_sha256"],
            normalized_cost=row["normalized_teacher_regret"], raw_cost=row["teacher_regret"],
            master_index=master_index, master_source=removed["source_policy"], master_ply=removed["ply"],
            master_episode_seed=removed["episode_seed"], master_trace_sha256=removed["trace_sha256"],
        ))
    return dict(groups), replacements


def _half_counts(counts):
    """Split each stage, tile and source quota with at most half a row of rounding."""
    stages, tiles, sources = Counter(), Counter(), Counter()
    for (stage, tile, source), count in counts.items():
        stages[stage] += count
        tiles[stage, tile] += count
        sources[source] += count
    start, end = ("start",), ("end",)
    edges = [(end, start, sum(counts.values()))]
    edges += [(start, ("stage", stage), count) for stage, count in sorted(stages.items())]
    edges += [(("stage", stage), ("tile", stage, tile), count) for (stage, tile), count in sorted(tiles.items())]
    edges += [(("source", source), end, count) for source, count in sorted(sources.items())]
    cells = {key: (("tile", key[0], key[1]), ("source", key[2]), count) for key, count in sorted(counts.items())}
    edges += list(cells.values())
    nodes = {key: index for index, key in enumerate(sorted({node for edge in edges for node in edge[:2]}))}
    super_start, super_end = len(nodes), len(nodes) + 1
    flow = prepared_data._Dinic(len(nodes) + 2)
    demand = Counter()
    tracking = {}
    for left, right, count in edges:
        lower, extra = divmod(count, 2)
        demand[left] -= lower
        demand[right] += lower
        tracking[left, right] = lower, flow.add_edge(nodes[left], nodes[right], extra)
    for key, amount in sorted(demand.items()):
        if amount > 0:
            flow.add_edge(super_start, nodes[key], amount)
        elif amount < 0:
            flow.add_edge(nodes[key], super_end, -amount)
    if flow.max_flow(super_start, super_end) != sum(n for n in demand.values() if n > 0):
        raise ValueError("Cannot split balanced source and tile quotas")
    return {key: lower + edge[3] - edge[1] for key, (left, right, _) in cells.items()
            for lower, edge in [tracking[left, right]]}


def _blocks(counts, blocks):
    if blocks == 1:
        return [counts]
    left = _half_counts(counts)
    right = {key: value - left[key] for key, value in counts.items()}
    return _blocks(left, blocks // 2) + _blocks(right, blocks // 2)


def _mix(master, independent, groups):
    total_blocks = SIZES[-1] // SIZES[0]
    original_tile_counts = Counter(row["max_tile"] for row in master)
    independent_groups = {tile: [i for i, row in enumerate(independent) if row["max_tile"] == tile] for tile in TILES}
    positions = Counter()
    mapping, mixed = [], []
    for block, counts in enumerate(_blocks({key: len(indices) for key, indices in groups.items()}, total_blocks)):
        selected = []
        for key, count in sorted(counts.items()):
            start = positions[key]
            selected.extend(dict(source="master", index=index) for index in groups[key][start:start + count])
            positions[key] += count
        ordinary = [master[item["index"]] for item in selected]
        if (Counter(row["stage"] for row in ordinary) != CONTROLS_PER_BLOCK
                or Counter(row["source_policy"] for row in ordinary) != SOURCES_PER_BLOCK):
            raise ValueError("Ordinary rows lost their fixed stage or policy quota")
        start = block * PER_TILE_PER_BLOCK
        for indices in independent_groups.values():
            selected.extend(dict(source="independent", index=index)
                            for index in indices[start:start + PER_TILE_PER_BLOCK])
        selected.sort(key=lambda item: _rank(item["source"], item["index"]))
        rows = [(master if item["source"] == "master" else independent)[item["index"]] for item in selected]
        tile_counts = Counter(row["max_tile"] for row in rows)
        if (len(rows) != SIZES[0] or any(abs(tile_counts[tile] - total / total_blocks) >= 1
                                        for tile, total in original_tile_counts.items())):
            raise ValueError("Block lost its fixed row budget or rounded board-size mix")
        mapping.extend(selected)
        mixed.extend(rows)
    return mixed, mapping


def _validate_mix(mixed, mapping, dev, independent):
    available = {tuple(row["d4_canonical"]) for row in dev}
    keys = {tuple(row["d4_canonical"]) for row in mixed}
    if len(mixed) != SIZES[-1] or len(keys) != len(mixed) or keys & available:
        raise ValueError("Mixed training master has duplicate or development-overlapping boards")
    if len({(item["source"], item["index"]) for item in mapping}) != len(mixed):
        raise ValueError("Mixed training master has a duplicate source row")
    for size in SIZES:
        block_count = size // SIZES[0]
        selected = [independent[item["index"]] for item in mapping[:size] if item["source"] == "independent"]
        if (Counter(row["max_tile"] for row in selected) != {tile: block_count * PER_TILE_PER_BLOCK for tile in TILES}
                or Counter(row["stage"] for row in mixed[:size])
                != {"early": size * 3 // 10, "middle": size * 3 // 10, "late": size * 4 // 10}):
            raise ValueError("Nested panel lost a matched size or stage quota")


def _construct(preparation, source_data, correction):
    inputs, master, dev, episodes, plan, context, old = _source_inputs(preparation, source_data, correction)
    high, by_tile = _scan(master, dev, episodes, plan, context, old)
    selected = _select_independent(high, SIZES[-1] // SIZES[0] * PER_TILE_PER_BLOCK)
    independent = [high[i] for i in selected]
    groups, replacements = _replace(master, independent, selected)
    mixed, mapping = _mix(master, independent, groups)
    _validate_mix(mixed, mapping, dev, independent)

    published = {(row["episode_seed"], row["ply"]) for row in old}
    for tile in TILES:
        rows = [row for row in independent if row["max_tile"] == tile]
        counts = Counter(row["episode_seed"] for row in rows)
        by_tile[str(tile)].update(
            selected_rows=len(rows), selected_independent_games=len(counts),
            selected_max_per_game=max(counts.values()), selected_patterns=_board_patterns(rows),
            selected_published_labels=sum((row["episode_seed"], row["ply"]) in published for row in rows),
        )
    diagnosis = dict(
        schema_version=1, source_policy="current-kev", trajectory_games=len(episodes),
        trajectory_plies=sum(len(episode["rows"]) for episode in episodes),
        stop_counts=dict(sorted(Counter(episode["result"]["stop"] for episode in episodes).items())),
        training_seeds=inputs["training_seeds"], final_test_seeds_used=0,
        rule=dict(minimum_legal_moves=2, minimum_normalized_cost=.5, actual_action_outside_teacher_best_set=True,
                  minimum_raw_cost_by_stage=context["raw_regret_cutoffs"], teacher_depth=context["teacher_depth"],
                  teacher_dll_sha256=context["teacher_dll_sha256"], d4_disjoint=True, minimum_ply_spacing=PLY_SPACING,
                  max_selected_rows_per_game_per_tile=TILE_GAME_CAP),
        tiles=by_tile, selected_rows=len(independent),
        selected_independent_games=len({row["episode_seed"] for row in independent}),
        diagnosis_scope="Observed policy choices and immediate slides on training-only boards. No rollout of counterfactual actions.",
    )
    return inputs, diagnosis, high, independent, replacements, mixed, mapping


def _diagnostic_text(diagnosis):
    rule = diagnosis["rule"]
    lines = [
        "第 7 轮训练种子错步诊断",
        "",
        f"来源为第 5 轮的 {diagnosis['trajectory_games']} 局独立训练种子轨迹，"
        f"共 {diagnosis['trajectory_plies']} 个实际走步。"
        f"其中 {diagnosis['stop_counts']['terminal']} 局自然终局，"
        f"{diagnosis['stop_counts']['capped']} 局达到步数上限。",
        "逐步使用走之前的盘面，统计最大块恰为 64 或 128 且至少有两种合法动作的局面。",
        "高代价要求实际走步落在老师 1% 近似并列最优集合之外，归一化代价至少 0.5。",
        f"早期原始代价门槛 {rule['minimum_raw_cost_by_stage']['early']:,.2f}，"
        f"中期 {rule['minimum_raw_cost_by_stage']['middle']:,.2f}，沿用第 5 轮口径。",
        "先排除与主集、开发集、历史夹具 D4 等价的盘面，再去重。方向比较为实际方向与老师最高分方向。",
        "两个动作的即时效果使用同一盘面、均在生成新砖前计算。终局或限步仅描述轨迹来源。",
        "",
    ]
    for tile, data in diagnosis["tiles"].items():
        lines.append(
            f"{tile} 块盘面出现 {data['actual']} 张、{data['actual_independent_games']} 局。"
            f"高代价错步有 {data['high_cost_rows']} 张、{data['high_cost_independent_games']} 局，"
            f"中位归一化代价 {data['median_normalized_cost']:.3f}。")
        for name, item in list(data["patterns"]["actual_to_teacher"].items())[:4]:
            lines.append(f"  {name} 有 {item['rows']} 张、{item['independent_games']} 局。")
        labels = {
            "teacher_opens_more_cells": "老师动作留下更多空格",
            "teacher_leaves_more_legal_moves": "老师动作留下更多合法方向",
            "teacher_merges_largest": "老师动作合并最大块",
            "teacher_keeps_largest_in_corner": "老师动作保住角落大块而实际动作移走",
        }
        for name, item in data["patterns"].get("slide_effect", {}).items():
            lines.append(f"  {labels[name]}有 {item['rows']} 张、{item['independent_games']} 局。")
        lines.append(
            f"  选 {data['selected_rows']} 张、覆盖 {data['selected_independent_games']} 局，"
            f"同类每局最多 {data['selected_max_per_game']} 张。"
            f"其中 {data['selected_published_labels']} 张复用已发表老师标签。")
        lines.append("")
    lines.extend([
        "训练面板按 1k、2k、4k、6k、8k 取同一排序的前缀。",
        "每千张各用 4 张上述 64 与 128 错步，与原主集同阶段同最大块的官方和 Stock 自走盘面等量对换。",
        "早／中／后固定 30%／30%／40%，每千张包含老师 400、官方 196、Stock 196、扰动老师 200、自走错步 8。",
        "五档沿用固定开发盘面。最终测试没有调用任何种子。",
    ])
    return "\n".join(lines) + "\n"


def _artifact_objects(inputs, diagnosis, high, independent, replacements, mixed, mapping):
    json_objects = {"inputs.json": inputs, "diagnostic.json": diagnosis}
    jsonl_objects = {"diagnostic-high-boards.jsonl": high, "independent-boards.jsonl": independent,
                     "replacements.jsonl": replacements}
    for size in SIZES:
        json_objects[f"train-{size}-index.json"] = mapping[:size]
        jsonl_objects[f"train-{size}.jsonl"] = mixed[:size]
    return json_objects, jsonl_objects


def _manifest(out, inputs, diagnosis, mixed, names):
    artifacts = {name: digest(out / name) for name in sorted(names)}
    datasets = {}
    for size in SIZES:
        train_name, index_name = f"train-{size}.jsonl", f"train-{size}-index.json"
        rows = mixed[:size]
        independent = [row for row in rows if row["source_policy"] == "current-kev"]
        datasets[str(size)] = dict(
            rows=size, train_file=str(out / train_name), train_sha256=artifacts[train_name],
            index_file=str(out / index_name), index_sha256=artifacts[index_name],
            stage_counts=dict(sorted(Counter(row["stage"] for row in rows).items())),
            source_counts=dict(sorted(Counter(row["source_policy"] for row in rows).items())),
            max_tile_counts={str(key): value for key, value in sorted(Counter(row["max_tile"] for row in rows).items())},
            independent_rows=len(independent), independent_games=len({row["episode_seed"] for row in independent}),
            independent_games_by_tile={str(tile): len({row["episode_seed"] for row in independent
                                                      if row["max_tile"] == tile}) for tile in TILES},
        )
    report = dict(
        schema_version=1, status="completed", sizes=list(SIZES), nested="common_ordered_prefix",
        selection_seed=ORDER_SEED, independent_per_1000_by_tile={str(tile): PER_TILE_PER_BLOCK for tile in TILES},
        judge="depth_3_search_teacher", source_stage_and_tile_matched=True,
        independent_file=str(out / "independent-boards.jsonl"), independent_sha256=artifacts["independent-boards.jsonl"],
        selected_independent_games=diagnosis["selected_independent_games"], dataset_inputs_sha256=artifacts["inputs.json"],
        master_file=inputs["master_file"], master_sha256=inputs["files"][inputs["master_file"]],
        dev_file=inputs["dev_file"], dev_sha256=inputs["files"][inputs["dev_file"]],
        diagnosis_file=str(out / "diagnostic.json"), diagnosis_text_file=str(out / "diagnostic.txt"),
        replacements_file=str(out / "replacements.jsonl"), datasets=datasets, artifacts=artifacts,
        final_test_seed_list_sha256=inputs["final_test_seed_list_sha256"], final_test_seeds_used=0,
    )
    report["identity"] = identity(report)
    return report


def _verify(out, built):
    report = _json(out / "manifest.json")
    inputs, diagnosis, _, _, _, mixed, _ = built
    json_objects, jsonl_objects = _artifact_objects(*built)
    if (any(_json(out / name) != obj for name, obj in json_objects.items())
            or any(read(out / name) != rows for name, rows in jsonl_objects.items())
            or (out / "diagnostic.txt").read_text(encoding="utf-8") != _diagnostic_text(diagnosis)
            or report != _manifest(out, inputs, diagnosis, mixed, {*json_objects, *jsonl_objects, "diagnostic.txt"})):
        raise ValueError("Round 7 nested data or provenance differs from the locked reconstruction")
    return report


def _paths(out, preparation, source_data, correction_data):
    out, preparation, source_data, correction_data = (
        Path(path).resolve() for path in (out, preparation, source_data, correction_data))
    for source in (preparation, source_data, correction_data.parent):
        if out.is_relative_to(source) or source.is_relative_to(out):
            raise ValueError("Round 7 data output must be separate from every source run")
    return out, preparation, source_data, correction_data


def prepare(out, preparation, source_data, correction_data):
    """Publish five locked nested training prefixes, or verify a completed publication."""
    out, preparation, source_data, correction_data = _paths(out, preparation, source_data, correction_data)
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        built = _construct(preparation, source_data, correction_data)
        if (out / "manifest.json").is_file():
            return _verify(out, built)
        inputs, diagnosis, _, _, _, mixed, _ = built
        json_objects, jsonl_objects = _artifact_objects(*built)
        names = {*json_objects, *jsonl_objects, "diagnostic.txt"}
        unexpected = {path.name for path in out.iterdir()} - {
            "run.lock", *names, *(name + ".tmp" for name in names), *(Path(name).stem + ".tmp" for name in names),
            "manifest.tmp",
        }
        if unexpected:
            raise ValueError(f"Unrecognized files in the Round 7 data output: {sorted(unexpected)}")
        if (out / "inputs.json").is_file() and _json(out / "inputs.json") != inputs:
            raise ValueError("Interrupted Round 7 data build has different source inputs")
        for name, obj in json_objects.items():
            write(out / name, obj)
        for name, rows in jsonl_objects.items():
            prepared_data._atomic_jsonl(out / name, rows)
        temporary = out / "diagnostic.txt.tmp"
        temporary.write_text(_diagnostic_text(diagnosis), encoding="utf-8", newline="\n")
        temporary.replace(out / "diagnostic.txt")
        report = _manifest(out, inputs, diagnosis, mixed, names)
        write(out / "manifest.json", report)
        return _verify(out, built)


def verify(out, preparation, source_data, correction_data):
    """Replay the sealed training inputs and recheck every row mapping and artifact."""
    out, preparation, source_data, correction_data = _paths(out, preparation, source_data, correction_data)
    if not (out / "manifest.json").is_file():
        raise ValueError("Round 7 data has no completed manifest")
    with RunLock(out):
        return _verify(out, _construct(preparation, source_data, correction_data))

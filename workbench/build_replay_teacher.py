"""Embed calibrated search-teacher moves for the seeds in the replay page."""

import argparse
import json
import re
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'src'))

from kev2048_release.game import DIRS, Game, flatten, nested
from kev2048_release.teacher import Teacher
from play_models import teacher_setup


def teacher_record(seed, teacher):
    game = Game.seeded(seed['seed'])
    opening = nested(game.state)
    if any(flatten(model['opening']) != game.state for model in seed['models']):
        raise ValueError(f"Opening mismatch for seed {seed['seed']}")
    turns = max(len(model['frames']) for model in seed['models'])
    moves = []
    while len(moves) < turns:
        values = teacher.values(game.state)
        if not values:
            break
        action = max(values, key=values.get)
        _, (row, col, tile) = game.step(action)
        moves.append([DIRS.index(action), row * 4 + col, tile, [values.get(key) for key in DIRS]])
    return dict(opening=opening, turns=turns, terminal=not teacher.values(game.state), moves=moves)


def build(page, preparation):
    spec = teacher_setup(ROOT / 'runs', preparation)
    if spec is None:
        raise ValueError('No calibrated local search teacher available')
    teacher = Teacher(*spec)
    html = page.read_text(encoding='utf-8')
    records = json.loads(re.search(r'<script type="application/json" id="records">(.*?)</script>', html, re.S)[1])
    teachers = {seed['seed']: teacher_record(seed, teacher) for seed in records['seeds']}
    payload = json.dumps(dict(depth=teacher.depth, seeds=teachers), separators=(',', ':'), allow_nan=False)
    updated, count = re.subn(r'(<script type="application/json" id="video-teacher-records">).*?(</script>)',
                             lambda match: match[1] + payload + match[2], html, flags=re.S)
    if count != 1:
        raise ValueError('Expected one teacher recording block')
    with NamedTemporaryFile(dir=page.parent, delete=False) as staged:
        staging_path = Path(staged.name)
        try:
            staged.write(updated.encode('utf-8'))
            staged.close()
            staging_path.replace(page)
        finally:
            staging_path.unlink(missing_ok=True)
    return {seed: len(record['moves']) for seed, record in teachers.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page', type=Path, default=HERE / 'replay.html')
    parser.add_argument('--preparation', type=Path)
    args = parser.parse_args()
    print(build(args.page, args.preparation))

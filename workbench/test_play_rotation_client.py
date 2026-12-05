"""Run the shipped rotation client against the three workbench protocol versions."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from live import PLAY_COMMANDS, Server
from play_session import PlayRequestError, PlaySession
from test_play_session import MODELS, decisions


CLIENT_TEST = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const [origin, version] = process.argv.slice(1);
async function run() {
  const html = await (await fetch(origin)).text();
  const source = html.match(/<script id="play-rotation-client">([\s\S]*?)<\/script>/)[1];
  const createClient = vm.runInNewContext(source + '\ncreatePlayRotationClient');
  const starts = [], probes = [];
  async function request(path, body, method = body ? 'POST' : 'GET') {
    if (path === '/play/start') starts.push(body);
    if (method === 'POST' && !body) probes.push(path);
    const headers = {Origin:origin};
    if (body) headers['Content-Type'] = 'application/json';
    return fetch(origin + path, {method, headers, body:JSON.stringify(body)});
  }
  let record = null, pending = Promise.resolve();
  const storage = {getItem:() => record, setItem:(_, text) => { record = text; }};
  const locks = {request:(_, action) => {
    const result = pending.then(action);
    pending = result.catch(() => {});
    return result;
  }};
  const client = createClient(request, storage, locks);
  const state = async () => (await request('/play/state')).json();
  const roster = ['teacher','official'];
  let current = await client.command('/play/start', {models:roster, mode:'endless', seed:1, rotation:true}, await state());
  for (let round = 0; round < 3; round++) {
    assert.equal(current.play_stats.round, round + 1);
    assert.equal(current.session.mode, 'endless');
    assert.equal(current.session.games.length, 1);
    assert.equal(current.session.games[0].model, roster[round % 2]);
    if (round === 0) assert.equal(current.session.seed, 1);
    while (current.session.active) {
      await new Promise(resolve => setTimeout(resolve, 10));
      current = await state();
    }
    assert.equal(current.session.games[0].status, 'terminal');
    // A freshly opened controller can restore the same lineup and position.
    const other = createClient(request, storage, locks);
    const displayed = other.view(current);
    assert.deepEqual(Array.from(displayed.session.rotation.models), roster);
    assert.equal(displayed.session.rotation.index, round % 2);
    const id = {id:current.session.id};
    if (round === 2) {
      const stopped = await other.command('/play/stop', id, displayed);
      assert.equal(client.view(stopped).session.rotation.active, false);
      if (version === 'legacy') await client.command('/play/rotation/next', id, displayed);
    } else if (version === 'legacy') {
      const results = await Promise.all([client, other].map(c => c.command('/play/rotation/next', id, displayed)));
      assert.equal(results[0].session.id, results[1].session.id);
      current = results[0];
    } else {
      current = await other.command('/play/rotation/next', id, displayed);
    }
  }
  assert.equal((await state()).play_stats.round, 3);
  assert.deepEqual(probes, version === 'current' ? [] : ['/play/rotation/next']);
  if (version === 'legacy') {
    assert.deepEqual(starts.map(body => Array.from(body.models)), [['teacher'],['official'],['teacher']]);
    assert.ok(starts.every(body => !('rotation' in body) && body.mode === 'endless'));
    assert.ok(starts.slice(1).every(body => !('seed' in body)));
  } else {
    assert.equal(starts.length, 1);
    assert.equal(starts[0].rotation, true);
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


@unittest.skipUnless(shutil.which("node"), "Node is required to run the studio JavaScript")
class RotationClientTests(unittest.TestCase):
    def test_legacy_and_native_servers(self):
        for version in ("legacy", "unadvertised", "current"):
            with self.subTest(version=version):
                self.check_version(version)

    def check_version(self, version):
        class Session(PlaySession):
            def _state(self):
                state = super()._state()
                if version != "current":
                    del state["supports_rotation"]
                return state

            def start(self, body):
                if version == "legacy" and set(body) - {"models", "seed", "mode", "cap"}:
                    raise PlayRequestError("新开对局参数无效。")
                return super().start(body)

        routes = dict(PLAY_COMMANDS)
        if version == "legacy":
            del routes["/play/rotation/next"]
        with tempfile.TemporaryDirectory() as out, patch.dict(PLAY_COMMANDS, routes, clear=True):
            play = Session(out, MODELS, lambda _: decisions)
            with Server(0, None, Path(__file__).with_name("replay.html"), play=play) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    run = subprocess.run(
                        ["node", "-e", CLIENT_TEST, f"http://127.0.0.1:{server.server_port}", version],
                        capture_output=True, encoding="utf-8", timeout=25,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()

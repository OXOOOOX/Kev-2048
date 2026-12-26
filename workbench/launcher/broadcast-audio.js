// Choose one cue for a displayed frame, including when two models move together.
function broadcastFrameCue(previous, frame) {
  if (!previous || previous.id !== frame.id) {
    const starting = ['loading','running','paced'].includes(frame.status);
    const newRound = frame.play_stats?.round > previous?.play_stats?.round;
    return starting && (frame.turn === 0 || newRound) ? 'start' : null;
  }
  const priority = ['move','merge','milestone','loss','goal'];
  let best = -1;
  for (const game of frame.games) {
    const old = previous.games.find(other => other.model === game.model);
    if (!old || game.turn < old.turn) continue;
    let cue;
    if (old.max_tile < 2048 && (game.max_tile >= 2048 || game.status === 'target')) cue = 'goal';
    else if (old.status !== 'terminal' && game.status === 'terminal') cue = 'loss';
    else if (game.turn > old.turn && game.action) {
      if (game.max_tile >= 128 && game.max_tile > old.max_tile) cue = 'milestone';
      else cue = game.gained > 0 ? 'merge' : 'move';
    }
    best = Math.max(best, priority.indexOf(cue));
  }
  return priority[best] || null;
}

function createBroadcastAudio(get) {
  const Audio = window.AudioContext || window.webkitAudioContext;
  const musicCheck = get('play-broadcast-music'), fxCheck = get('play-broadcast-effects');
  const musicButton = get('bc-music'), fxButton = get('bc-effects'), status = get('play-music-status');
  const musicKey = 'kev.broadcast.music.v1', fxKey = 'kev.broadcast.effects.v1';
  // Times in the original cue bank, in seconds.
  const clips = {move:[0,.09], merge:[.15,.245], milestone:[.45,.55],
    goal:[1.1,1], loss:[2.2,1.45], start:[3.8,.625]};
  function preferred(key) {
    try { return localStorage.getItem(key) !== 'off'; } catch { return true; }
  }
  let musicOn = preferred(musicKey), fxOn = preferred(fxKey), audience = false;
  let context, mix, speakers, musicGain, duck, fxGain, capture, loop, bank;
  let loadingMusic, loadingFx, musicFailed = false, fxFailed = false, silentRecording = false;
  let previous = null, lastStartId = null, lastTap = -1, quietUntil = 0, pending = null;
  const voices = new Set();

  function render() {
    const audible = audience && context?.state === 'running';
    const playing = Boolean(audible && musicOn && loop), effects = Boolean(audible && fxOn && bank);
    musicCheck.checked = musicOn;
    fxCheck.checked = fxOn;
    musicCheck.disabled = fxCheck.disabled = musicButton.disabled = fxButton.disabled = !Audio;
    musicButton.setAttribute('aria-pressed', String(playing));
    fxButton.setAttribute('aria-pressed', String(effects));
    musicButton.textContent = !Audio ? '配乐不可用' : playing ? '静音配乐' : musicFailed ? '重试配乐' : '播放配乐';
    fxButton.textContent = !Audio ? '音效不可用' : effects ? '关闭音效' : fxFailed ? '重试音效' : '开启音效';
    status.textContent = silentRecording ? '此浏览器只能录制无声视频。'
      : (musicOn && musicFailed) || (fxOn && fxFailed) ? '声音未能加载，重新开启可重试。' : '';
    status.hidden = !status.textContent;
  }

  function holdGain(param, now) {
    if (typeof param.cancelAndHoldAtTime === 'function') param.cancelAndHoldAtTime(now);
    else {
      param.cancelScheduledValues(now);
      param.setValueAtTime(param.value, now);
    }
  }

  function prepare() {
    if (context) return;
    context = new Audio();
    mix = context.createGain();
    speakers = context.createGain();
    speakers.gain.value = 0;
    musicGain = context.createGain();
    musicGain.gain.value = 0;
    duck = context.createGain();
    fxGain = context.createGain();
    musicGain.connect(duck).connect(mix);
    fxGain.connect(mix);
    mix.connect(speakers).connect(context.destination);
    context.addEventListener('statechange', render);
  }

  async function decode(id) {
    const raw = atob(get(id).textContent);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return context.decodeAudioData(bytes.buffer);
  }
  async function loadMusic() {
    loadingMusic = true;
    musicFailed = false;
    try {
      const buffer = await decode('broadcast-music-data');
      loop = context.createBufferSource();
      loop.buffer = buffer;
      loop.loop = true;
      loop.loopStart = 0;
      loop.loopEnd = buffer.duration;
      loop.connect(musicGain);
      const now = context.currentTime;
      holdGain(musicGain.gain, now);
      musicGain.gain.setValueAtTime(0, now);
      loop.start(now);
      musicGain.gain.setTargetAtTime(musicOn ? .55 : 0, now, .12);
    } catch { loop = null; musicFailed = true; }
    finally { loadingMusic = false; render(); }
  }
  async function loadEffects() {
    loadingFx = true;
    fxFailed = false;
    try {
      bank = await decode('broadcast-effects-data');
      if (pending && performance.now() - pending.at < 500) playCue(pending.cue);
    } catch { fxFailed = true; }
    finally { pending = null; loadingFx = false; render(); }
  }

  function playCue(cue) {
    if (!fxOn || !(audience || capture) || !context) return;
    const tap = cue === 'move' || cue === 'merge';
    if (!bank) {
      if (!tap) pending = {cue, at:performance.now()};
      return;
    }
    if (context.state !== 'running') return;
    const now = context.currentTime, [offset, duration] = clips[cue];
    if (tap && (now < quietUntil || now - lastTap < .085)) return;
    if (tap) lastTap = now;
    else {
      quietUntil = now + duration;
      holdGain(duck.gain, now);
      duck.gain.setTargetAtTime(.68, now, .045);
      duck.gain.setTargetAtTime(1, quietUntil, .22);
    }
    const voice = context.createBufferSource();
    voice.buffer = bank;
    voice.connect(fxGain);
    voices.add(voice);
    voice.onended = () => { voice.disconnect(); voices.delete(voice); };
    voice.start(now, offset, duration);
  }

  function update() {
    const active = audience || Boolean(capture);
    try {
      if (Audio && (capture || (active && (musicOn || fxOn)))) prepare();
      if (context) {
        const now = context.currentTime;
        // Only the projection window drives speakers. Both record buttons use the same mix.
        speakers.gain.setTargetAtTime(audience ? 1 : 0, now, .015);
        musicGain.gain.setTargetAtTime(loop && musicOn ? .55 : 0, now, .08);
        fxGain.gain.setTargetAtTime(fxOn ? .82 : 0, now, .008);
        if (!active || !fxOn) {
          pending = null;
          for (const voice of voices) voice.stop();
          quietUntil = 0;
          holdGain(duck.gain, now);
          duck.gain.setTargetAtTime(1, now, .04);
        }
        if (capture || (audience && (musicOn || fxOn))) {
          if (context.state !== 'running') context.resume().catch(render);
          if (musicOn && !loop && !loadingMusic) loadMusic();
          if (fxOn && !bank && !loadingFx) loadEffects();
        } else if (context.state === 'running') {
          context.suspend().catch(render);
        }
      }
    } catch { musicFailed = fxFailed = true; }
    render();
  }

  function setPreference(key, enabled, save = true) {
    if (key === musicKey) musicOn = enabled;
    else fxOn = enabled;
    if (save) {
      try { localStorage.setItem(key, enabled ? 'on' : 'off'); } catch {}
    }
    update();
  }
  musicCheck.addEventListener('change', () => setPreference(musicKey, musicCheck.checked));
  fxCheck.addEventListener('change', () => setPreference(fxKey, fxCheck.checked));
  musicButton.addEventListener('click', () => setPreference(musicKey, musicButton.getAttribute('aria-pressed') !== 'true'));
  fxButton.addEventListener('click', () => setPreference(fxKey, fxButton.getAttribute('aria-pressed') !== 'true'));
  window.addEventListener('storage', event => {
    if (event.key === musicKey || event.key === fxKey) setPreference(event.key, event.newValue !== 'off', false);
  });

  function detach() {
    if (capture) {
      mix.disconnect(capture);
      for (const track of capture.stream.getTracks()) track.stop();
      capture = null;
    }
    silentRecording = false;
    update();
  }
  render();
  return {
    observe(frame) {
      if (!frame?.id || !frame.games.length ||
          ['connecting','reconnecting','waiting','disabled'].includes(frame.status)) {
        previous = null;
        return;
      }
      if (frame.status === 'review') return;
      const cue = broadcastFrameCue(previous, frame);
      previous = frame;
      if (cue === 'start') {
        if (frame.id === lastStartId) return;
        lastStartId = frame.id;
      }
      if (cue) playCue(cue);
    },
    setAudience(visible) {
      audience = visible;
      if (!visible) previous = null;
      update();
    },
    attach(stream) {
      if (!Audio) return false;
      try {
        prepare();
        capture = context.createMediaStreamDestination();
        mix.connect(capture);
        stream.addTrack(capture.stream.getAudioTracks()[0]);
        update();
        return true;
      } catch { detach(); return false; }
    },
    detach,
    reportSilentRecording() {
      silentRecording = true;
      render();
    }
  };
}

"""Generate a seamless, smooth, non-choppy 16-bar D-major loop for live broadcast."""
from pathlib import Path
import numpy as np
from scipy import signal
import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT_OGG = HERE / "launcher" / "tile-hop.ogg"

SR = 44100
BPM = 108
BARS = 16
BEATS_PER_BAR = 4
BEAT_SAMPLES = SR * 60 // BPM       # 24500 samples exact
BAR_SAMPLES = BEAT_SAMPLES * 4      # 98000 samples exact
SIXTEENTH = BEAT_SAMPLES // 4       # 6125 samples exact
LOOP_SAMPLES = BAR_SAMPLES * BARS   # 1,568,000 samples exact (35.555556s)


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def raised_cos_fade(length: int, fade_in: bool = True) -> np.ndarray:
    t = np.linspace(0.0, np.pi, length, endpoint=False)
    curve = 0.5 * (1.0 - np.cos(t))
    return curve if fade_in else 1.0 - curve


def add_stereo(buf: np.ndarray, start: int, left: np.ndarray, right: np.ndarray | None = None) -> None:
    if right is None:
        right = left
    n = len(left)
    end = start + n
    if end <= 0 or start >= len(buf):
        return
    src_a = max(0, -start)
    dst_a = max(0, start)
    dst_b = min(len(buf), end)
    src_b = src_a + (dst_b - dst_a)
    buf[dst_a:dst_b, 0] += left[src_a:src_b]
    buf[dst_a:dst_b, 1] += right[src_a:src_b]


def pan_gains(pan: float) -> tuple[float, float]:
    """Equal-power pan in [0, 1] (0.5 = center)."""
    angle = np.clip(pan, 0.0, 1.0) * (np.pi * 0.5)
    return float(np.cos(angle)), float(np.sin(angle))


def make_pad_chord(midis: list[int], dur_sec: float, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Warm mono-compatible analog silk pad with gentle stereo shimmer."""
    attack = int(0.42 * sr)
    release = int(0.60 * sr)
    total = int(round(dur_sec * sr)) + release
    t = np.arange(total) / sr
    left = np.zeros(total, dtype=np.float64)
    right = np.zeros(total, dtype=np.float64)

    for idx, m in enumerate(midis):
        f = midi_to_hz(m)
        det = 0.24 + 0.04 * (idx % 3)
        center = 0.72 * np.sin(2 * np.pi * f * t + idx * 0.7) + 0.14 * np.sin(4 * np.pi * f * t + idx * 1.1)
        side_l = 0.22 * np.sin(2 * np.pi * (f - det) * t + idx * 1.3)
        side_r = 0.22 * np.sin(2 * np.pi * (f + det) * t + idx * 1.3)
        gl, gr = pan_gains(0.42 + 0.16 * (idx / max(1, len(midis) - 1)))
        weight = 1.0 if idx > 0 else 0.80
        left += weight * (center * gl + side_l)
        right += weight * (center * gr + side_r)

    env = np.ones(total, dtype=np.float64)
    env[:attack] = raised_cos_fade(attack, True)
    env[-release:] = raised_cos_fade(release, False)
    scale = 1.0 / max(1, len(midis))
    return left * env * scale, right * env * scale


def make_rhodes_note(midi: int, dur_sec: float, vel: float = 0.8, sr: int = SR) -> np.ndarray:
    """Warm Rhodes electric piano with clear chime tine and lush sustain."""
    tail = 0.90
    total = int(round((dur_sec + tail) * sr))
    t = np.arange(total) / sr
    f = midi_to_hz(midi)

    # Warm fundamental + 2nd/3rd harmonics + bell tine sparkle on 4th/7th
    body = (
        1.00 * np.sin(2 * np.pi * f * t) * np.exp(-t / 2.2)
        + 0.36 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 1.15)
        + 0.12 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.55)
        + 0.18 * vel * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t / 0.11)
        + 0.08 * vel * np.sin(2 * np.pi * 7 * f * t) * np.exp(-t / 0.045)
    )
    attack = int(0.006 * sr)
    body[:attack] *= raised_cos_fade(attack, True)
    rel_start = int(round(dur_sec * sr))
    rel_len = total - rel_start
    if rel_len > 0:
        body[rel_start:] *= raised_cos_fade(rel_len, False)
    return body * (0.34 * vel)


def make_bass_note(midi: int, dur_sec: float, vel: float = 0.9, sr: int = SR) -> np.ndarray:
    """Smooth, round, legato warm bass with clean pitch definition."""
    release = 0.14
    total = int(round((dur_sec + release) * sr))
    t = np.arange(total) / sr
    f = midi_to_hz(midi)

    sig = (
        1.00 * np.sin(2 * np.pi * f * t) * np.exp(-t / 2.4)
        + 0.42 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.75)
        + 0.14 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.28)
    )
    attack = int(0.012 * sr)
    sig[:attack] *= raised_cos_fade(attack, True)
    rel_len = int(round(release * sr))
    sig[-rel_len:] *= raised_cos_fade(rel_len, False)
    return sig * (0.42 * vel)


def make_melody_note(midi: int, dur_sec: float, vel: float = 0.8, sr: int = SR) -> np.ndarray:
    """Sweet, singing electric-kalimba / soft bell-flute melody tone."""
    release = 0.36
    total = int(round((dur_sec + release) * sr))
    t = np.arange(total) / sr
    f = midi_to_hz(midi)

    vib_depth = 0.0014 * np.clip((t - 0.14) / 0.25, 0.0, 1.0)
    phase = 2 * np.pi * f * t + (vib_depth * f / 4.8) * (1.0 - np.cos(2 * np.pi * 4.8 * t))
    sig = (
        0.92 * np.sin(phase) * np.exp(-t / 2.1)
        + 0.30 * np.sin(2 * phase) * np.exp(-t / 0.95)
        + 0.10 * np.sin(3 * phase) * np.exp(-t / 0.35)
        + 0.14 * vel * np.sin(4 * phase) * np.exp(-t / 0.06)
    )
    attack = int(0.012 * sr)
    sig[:attack] *= raised_cos_fade(attack, True)
    rel_len = int(round(release * sr))
    sig[-rel_len:] *= raised_cos_fade(rel_len, False)
    return sig * (0.34 * vel)


def make_soft_kick(vel: float = 1.0, sr: int = SR) -> np.ndarray:
    """Warm, punchy-yet-pillowy lo-fi kick."""
    total = int(0.24 * sr)
    t = np.arange(total) / sr
    freq = 48.0 + 78.0 * np.exp(-t / 0.022)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    amp = np.exp(-t / 0.085)
    att = int(0.003 * sr)
    amp[:att] *= raised_cos_fade(att, True)
    amp[-int(0.02 * sr):] *= raised_cos_fade(int(0.02 * sr), False)
    # Tiny warm 150Hz thump harmonic
    thump = 0.15 * np.sin(2 * np.pi * 115.0 * t) * np.exp(-t / 0.018)
    return (np.sin(phase) * amp + thump) * (0.44 * vel)


def make_brush_rim(noise_l: np.ndarray, noise_r: np.ndarray, vel: float = 0.7, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Crisp-yet-gentle brushed rim/snare whisper using deterministic noise slice."""
    total = len(noise_l)
    t = np.arange(total) / sr
    sos = signal.butter(3, [1200.0, 5600.0], btype="bandpass", fs=sr, output="sos")
    nl = signal.sosfilt(sos, noise_l)
    nr = signal.sosfilt(sos, noise_r)
    wood = (
        0.24 * np.sin(2 * np.pi * 225.0 * t) * np.exp(-t / 0.022)
        + 0.16 * np.sin(2 * np.pi * 430.0 * t) * np.exp(-t / 0.014)
    )
    env = np.exp(-t / 0.038)
    att = int(0.003 * sr)
    env[:att] *= raised_cos_fade(att, True)
    env[-int(0.015 * sr):] *= raised_cos_fade(int(0.015 * sr), False)
    return (nl * 0.85 + wood) * env * (0.28 * vel), (nr * 0.85 + wood) * env * (0.28 * vel)


def make_stereo_reverb_ir(sr: int = SR, dur: float = 1.45) -> np.ndarray:
    """Airy, damped algorithmic stereo room impulse response."""
    rng = np.random.default_rng(204804)
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    ir = np.zeros((n, 2), dtype=np.float64)

    early_ms = [11, 17, 23, 31, 43, 55, 71]
    for i, ms in enumerate(early_ms):
        idx = int(ms * 0.001 * sr)
        amp = 0.18 * (0.85 ** i)
        if i % 2 == 0:
            ir[idx, 0] += amp
            ir[idx + 17, 1] += amp * 0.75
        else:
            ir[idx, 1] += amp
            ir[idx + 19, 0] += amp * 0.75

    tail_env = np.exp(-t / 0.34)
    predelay = int(0.016 * sr)
    tail_env[:predelay] = raised_cos_fade(predelay, True) * tail_env[predelay]
    raw_l = rng.standard_normal(n) * tail_env
    raw_r = rng.standard_normal(n) * tail_env

    sos_lp = signal.butter(3, 4200.0, btype="lowpass", fs=sr, output="sos")
    sos_hp = signal.butter(2, 160.0, btype="highpass", fs=sr, output="sos")
    ir[:, 0] += 0.048 * signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, raw_l))
    ir[:, 1] += 0.048 * signal.sosfilt(sos_hp, signal.sosfilt(sos_lp, raw_r))
    return ir * 0.80


def build_track() -> np.ndarray:
    rng = np.random.default_rng(2048108)
    two_passes = 2 * LOOP_SAMPLES

    pad_bus = np.zeros((two_passes, 2), dtype=np.float64)
    rhodes_bus = np.zeros((two_passes, 2), dtype=np.float64)
    bass_bus = np.zeros((two_passes, 2), dtype=np.float64)
    melody_bus = np.zeros((two_passes, 2), dtype=np.float64)
    drum_bus = np.zeros((two_passes, 2), dtype=np.float64)

    D3, E3, Fs3, G3, A3, B3, Cs4, D4, E4, Fs4, G4, A4, B4 = (
        50, 52, 54, 55, 57, 59, 61, 62, 64, 66, 67, 69, 71
    )
    A1, B1, D2, E2, Fs2, G2 = 33, 35, 38, 40, 42, 43

    bars_spec = [
        # Section A (Bars 1-8)
        [(0, 4, D2,  [Fs3, A3, Cs4, E4, A4])],          # 1: Dmaj9
        [(0, 4, B1,  [Fs3, A3, Cs4, D4, Fs4])],         # 2: Bm9
        [(0, 4, G2,  [Fs3, A3, B3, D4, G4])],           # 3: Gmaj9
        [(0, 4, A1,  [G3, B3, Cs4, Fs4, A4])],          # 4: A13
        [(0, 4, Fs2, [E3, A3, B3, Cs4, Fs4])],          # 5: F#m7(11)
        [(0, 4, B1,  [D3, A3, Cs4, Fs4, A4])],          # 6: Bm9
        [(0, 4, E2,  [G3, B3, D4, Fs4, A4])],           # 7: Em9
        [(0, 2, A1,  [G3, B3, D4, E4, A4]),             # 8a: A9sus4
         (2, 2, A1,  [G3, B3, Cs4, E4, G4])],           # 8b: A9
        # Section B (Bars 9-16)
        [(0, 4, G2,  [Fs3, A3, B3, D4, Fs4])],          # 9: Gmaj9
        [(0, 4, Fs2, [E3, A3, Cs4, E4, A4])],           # 10: F#m7
        [(0, 4, E2,  [G3, B3, D4, Fs4, A4])],           # 11: Em9
        [(0, 2, A1,  [G3, B3, D4, E4, A4]),             # 12a: A9sus4
         (2, 2, A1,  [G3, B3, Cs4, E4, A4])],           # 12b: A9
        [(0, 4, D2,  [Fs3, A3, Cs4, E4, Fs4])],         # 13: Dmaj9
        [(0, 4, B1,  [D3, A3, Cs4, Fs4, A4])],          # 14: Bm9
        [(0, 4, E2,  [G3, B3, D4, Fs4, B4])],           # 15: Em9
        [(0, 2, A1,  [G3, B3, Cs4, Fs4, A4]),           # 16a: A13
         (2, 2, A1,  [G3, B3, Cs4, E4, G4])],           # 16b: A9
    ]

    bass_patterns = [
        [(0.0, 2.3, 0, 0.92), (2.5, 1.4, 7, 0.76), (3.5, 0.7, 4, 0.70)],
        [(0.0, 2.3, 0, 0.90), (2.5, 1.0, 7, 0.74), (3.5, 0.7, 2, 0.68)],
        [(0.0, 1.8, 0, 0.92), (1.5, 1.4, 7, 0.70), (3.0, 1.2, 4, 0.76)],
        [(0.0, 1.9, 0, 0.90), (2.0, 1.1, 7, 0.74), (3.0, 1.2, 5, 0.74)],
    ]

    melody_notes = [
        # Phrase 1 (Bars 1-4)
        (0, 0.5, 69, 1.5, 0.76),  # A4
        (0, 2.0, 71, 1.0, 0.78),  # B4
        (0, 3.0, 73, 1.4, 0.84),  # C#5
        (1, 0.5, 74, 2.2, 0.86),  # D5
        (1, 3.0, 73, 1.2, 0.76),  # C#5
        (2, 0.0, 71, 1.8, 0.82),  # B4
        (2, 2.0, 69, 1.2, 0.75),  # A4
        (2, 3.5, 67, 1.0, 0.72),  # G4
        (3, 0.5, 66, 2.0, 0.78),  # F#4
        (3, 2.5, 69, 1.8, 0.80),  # A4

        # Phrase 2 (Bars 5-8)
        (4, 0.5, 73, 1.5, 0.80),  # C#5
        (4, 2.0, 71, 1.2, 0.75),  # B4
        (4, 3.5, 69, 1.0, 0.72),  # A4
        (5, 0.5, 71, 2.4, 0.82),  # B4
        (5, 3.0, 66, 1.2, 0.72),  # F#4
        (6, 0.0, 67, 1.6, 0.78),  # G4
        (6, 1.5, 69, 1.5, 0.82),  # A4
        (6, 3.0, 71, 1.3, 0.84),  # B4
        (7, 0.5, 69, 3.2, 0.78),  # A4

        # Phrase 3 (Bars 9-12, Section B)
        (8, 0.5, 74, 1.5, 0.84),  # D5
        (8, 2.0, 76, 1.2, 0.86),  # E5
        (8, 3.5, 74, 1.1, 0.80),  # D5
        (9, 0.5, 73, 2.0, 0.82),  # C#5
        (9, 2.5, 69, 1.5, 0.76),  # A4
        (10, 0.0, 71, 1.8, 0.82), # B4
        (10, 2.0, 74, 1.2, 0.82), # D5
        (10, 3.5, 73, 1.0, 0.76), # C#5
        (11, 0.5, 71, 1.5, 0.78), # B4
        (11, 2.0, 69, 2.0, 0.80), # A4

        # Phrase 4 (Bars 13-16)
        (12, 0.5, 78, 1.5, 0.84), # F#5
        (12, 2.0, 76, 1.2, 0.80), # E5
        (12, 3.5, 74, 1.2, 0.78), # D5
        (13, 0.5, 73, 2.2, 0.82), # C#5
        (13, 3.0, 71, 1.2, 0.74), # B4
        (14, 0.0, 67, 1.6, 0.76), # G4
        (14, 1.5, 69, 1.6, 0.80), # A4
        (14, 3.0, 71, 1.3, 0.80), # B4
        (15, 0.5, 69, 1.6, 0.78), # A4
        (15, 2.5, 64, 1.8, 0.74), # E4
    ]

    beat_sec = 60.0 / BPM

    # Pre-generate deterministic 1-bar rim noise per bar so Pass 1 and Pass 2 match identically
    rim_len = int(0.16 * SR)
    rim_noise = [(rng.standard_normal(rim_len), rng.standard_normal(rim_len)) for _ in range(BARS * 2)]

    for rep in range(2):
        rep_offset = rep * LOOP_SAMPLES

        for bar_idx, segments in enumerate(bars_spec):
            bar_start = rep_offset + bar_idx * BAR_SAMPLES

            for seg_beat, seg_len, _, chord_midis in segments:
                seg_start = bar_start + int(round(seg_beat * BEAT_SAMPLES))
                seg_dur = seg_len * beat_sec

                # 1. Warm Analog Silk Pad
                p_l, p_r = make_pad_chord(chord_midis, seg_dur)
                add_stereo(pad_bus, seg_start, p_l, p_r)

                # 2. Legato Warm Rhodes
                for n_idx, midi in enumerate(chord_midis):
                    strum = int(round(n_idx * 0.020 * SR))
                    vel = 0.74 + 0.05 * (n_idx % 2)
                    note = make_rhodes_note(midi, seg_dur, vel=vel)
                    gl, gr = pan_gains(0.38 + 0.24 * (n_idx / max(1, len(chord_midis) - 1)))
                    add_stereo(rhodes_bus, seg_start + strum, note * gl, note * gr)

                # Soft rhythmic comping pulses on beat 2.5 and beat 3 for gentle lofi motion
                if seg_len == 4:
                    for pulse_beat, pulse_dur, p_vel in ((1.5, 1.2, 0.36), (2.0, 2.0, 0.48)):
                        touch_start = bar_start + int(round(pulse_beat * BEAT_SAMPLES))
                        for n_idx, midi in enumerate(chord_midis[1:4]):
                            strum = int(round(n_idx * 0.015 * SR))
                            note = make_rhodes_note(midi, pulse_dur * beat_sec, vel=p_vel)
                            gl, gr = pan_gains(0.60 - 0.14 * n_idx)
                            add_stereo(rhodes_bus, touch_start + strum, note * gl, note * gr)

            # 3. Smooth Warm Round Bass
            b_pat = bass_patterns[bar_idx % len(bass_patterns)]
            root_midi = segments[0][2]
            for b_off, b_dur, semi, b_vel in b_pat:
                pos = bar_start + int(round(b_off * BEAT_SAMPLES))
                bn = make_bass_note(root_midi + semi, b_dur * beat_sec, vel=b_vel)
                add_stereo(bass_bus, pos, bn * 0.707, bn * 0.707)

            # 5a. Warm pillowy kick on beats 1 and 3 (+ subtle syncopation)
            kick1 = make_soft_kick(0.96)
            kick3 = make_soft_kick(0.84)
            add_stereo(drum_bus, bar_start, kick1 * 0.707, kick1 * 0.707)
            add_stereo(drum_bus, bar_start + 2 * BEAT_SAMPLES, kick3 * 0.707, kick3 * 0.707)
            if bar_idx % 2 == 1:
                ghost = make_soft_kick(0.50)
                add_stereo(drum_bus, bar_start + 3 * BEAT_SAMPLES + 3 * SIXTEENTH, ghost * 0.707, ghost * 0.707)
            if bar_idx % 4 == 2:
                pick = make_soft_kick(0.46)
                add_stereo(drum_bus, bar_start + BEAT_SAMPLES + 2 * SIXTEENTH, pick * 0.707, pick * 0.707)

            # 5b. Crisp-yet-soft brushed rim whisper on beats 2 and 4
            for b_i, beat in enumerate((1, 3)):
                nl_src, nr_src = rim_noise[bar_idx * 2 + b_i]
                rl, rr = make_brush_rim(nl_src, nr_src, vel=0.75 if beat == 1 else 0.82)
                add_stereo(drum_bus, bar_start + beat * BEAT_SAMPLES, rl, rr)

        # 4. Flowing Legato Melody
        for bar_idx, b_off, midi, dur_b, vel in melody_notes:
            pos = rep_offset + bar_idx * BAR_SAMPLES + int(round(b_off * BEAT_SAMPLES))
            mn = make_melody_note(midi, dur_b * beat_sec, vel=vel)
            gl, gr = pan_gains(0.54)
            add_stereo(melody_bus, pos, mn * gl, mn * gr)

    # 5c. Continuous Silky 16th-note Brushed Shaker (1-pass noise tiled identically for 2 passes)
    shaker_1p_l = rng.standard_normal(LOOP_SAMPLES)
    shaker_1p_r = rng.standard_normal(LOOP_SAMPLES)
    shaker_noise_l = np.tile(shaker_1p_l, 2)
    shaker_noise_r = np.tile(shaker_1p_r, 2)
    sos_shaker = signal.butter(3, [3200.0, 8800.0], btype="bandpass", fs=SR, output="sos")
    sh_l = signal.sosfilt(sos_shaker, shaker_noise_l)
    sh_r = signal.sosfilt(sos_shaker, shaker_noise_r)

    shaker_env = np.full(two_passes, 0.24, dtype=np.float64)
    total_16ths = 2 * BARS * 16
    shaker_hit = np.exp(-np.arange(SIXTEENTH) / (0.028 * SR))
    shaker_hit[:int(0.003 * SR)] *= raised_cos_fade(int(0.003 * SR), True)
    for step in range(total_16ths):
        swing = int(0.07 * SIXTEENTH) if (step % 2 == 1) else 0
        pos = step * SIXTEENTH + swing
        if step % 4 == 0:
            amp = 0.82
        elif step % 2 == 0:
            amp = 0.62
        else:
            amp = 0.36
        end = min(two_passes, pos + SIXTEENTH)
        shaker_env[pos:end] += amp * shaker_hit[:end - pos]
    sos_smooth = signal.butter(2, 110.0, btype="lowpass", fs=SR, output="sos")
    shaker_env = np.clip(signal.sosfilt(sos_smooth, shaker_env), 0.14, 1.3)
    # Mix center + gentle stereo width so shaker feels airy without harsh L-R phase
    sh_mid = 0.5 * (sh_l + sh_r)
    sh_side = 0.35 * (sh_l - sh_r)
    drum_bus[:, 0] += (sh_mid + sh_side) * shaker_env * 0.082
    drum_bus[:, 1] += (sh_mid - sh_side) * shaker_env * 0.082

    # Warm filtering on Pad
    sos_pad_lp = signal.butter(4, 860.0, btype="lowpass", fs=SR, output="sos")
    sos_pad_hp = signal.butter(2, 130.0, btype="highpass", fs=SR, output="sos")
    pad_bus = signal.sosfilt(sos_pad_hp, signal.sosfilt(sos_pad_lp, pad_bus, axis=0), axis=0)

    # Gentle stereo tremolo on Rhodes (exact integer cycles per LOOP_SAMPLES)
    t_all = np.arange(two_passes) / SR
    trem_freq = 80.0 / (LOOP_SAMPLES / SR)
    trem_l = 1.0 - 0.12 * (0.5 + 0.5 * np.sin(2 * np.pi * trem_freq * t_all))
    trem_r = 1.0 - 0.12 * (0.5 - 0.5 * np.sin(2 * np.pi * trem_freq * t_all))
    rhodes_bus[:, 0] *= trem_l
    rhodes_bus[:, 1] *= trem_r

    # Ping-pong stereo dotted-8th delay on Melody
    d_l = 3 * SIXTEENTH
    d_r = 6 * SIXTEENTH
    delayed = np.zeros_like(melody_bus)
    fb_l, fb_r = 0.34, 0.22
    tap_l = melody_bus[:, 0].copy()
    tap_r = melody_bus[:, 1].copy()
    sos_delay_lp = signal.butter(2, 3200.0, btype="lowpass", fs=SR, output="sos")
    for _ in range(4):
        tap_l_f = signal.sosfilt(sos_delay_lp, tap_l)
        tap_r_f = signal.sosfilt(sos_delay_lp, tap_r)
        next_l = np.zeros(two_passes, dtype=np.float64)
        next_r = np.zeros(two_passes, dtype=np.float64)
        next_l[d_l:] = tap_r_f[:-d_l] * fb_l + tap_l_f[:-d_l] * 0.10
        next_r[d_r:] = tap_l_f[:-d_r] * fb_r + tap_r_f[:-d_r] * 0.10
        delayed[:, 0] += next_l
        delayed[:, 1] += next_r
        tap_l, tap_r = next_l, next_r
    melody_wet = melody_bus + delayed * 0.65

    # Balanced, warm-yet-clear mix
    dry = (
        0.34 * pad_bus
        + 0.48 * rhodes_bus
        + 0.50 * bass_bus
        + 0.56 * melody_wet
        + 0.55 * drum_bus
    )

    reverb_send = (
        0.36 * pad_bus
        + 0.45 * rhodes_bus
        + 0.52 * melody_wet
        + 0.18 * drum_bus
    )
    ir = make_stereo_reverb_ir(SR, dur=1.45)
    wet_l = signal.fftconvolve(reverb_send[:, 0], ir[:, 0], mode="full")[:two_passes]
    wet_r = signal.fftconvolve(reverb_send[:, 1], ir[:, 1], mode="full")[:two_passes]
    wet = np.column_stack((wet_l, wet_r))

    full_mix = dry + 0.36 * wet

    # Warm master EQ across both passes so filter memory wraps seamlessly into pass 2
    sos_sub = signal.butter(2, 30.0, btype="highpass", fs=SR, output="sos")
    sos_top = signal.butter(2, 13500.0, btype="lowpass", fs=SR, output="sos")
    full_eq = signal.sosfilt(sos_top, signal.sosfilt(sos_sub, full_mix, axis=0), axis=0)

    # Take the 2nd pass [LOOP_SAMPLES : 2 * LOOP_SAMPLES] for exact periodic wrap
    loop = full_eq[LOOP_SAMPLES : 2 * LOOP_SAMPLES].copy()
    loop -= np.mean(loop, axis=0, keepdims=True)

    # Gentle warm glue saturation + RMS target (~0.175, peak <= 0.78)
    loop = np.tanh(loop * 1.12) / 1.12
    rms = np.sqrt(np.mean(loop ** 2))
    target_rms = 0.175
    loop *= target_rms / (rms + 1e-12)
    peak = np.max(np.abs(loop))
    if peak > 0.78:
        loop *= 0.78 / peak

    return loop.astype(np.float32)


def main() -> None:
    loop = build_track()
    chunk = SR
    with sf.SoundFile(str(OUT_OGG), mode="w", samplerate=SR, channels=2, format="OGG", subtype="VORBIS") as f:
        f.title = "Tile Hop"
        for i in range(0, len(loop), chunk):
            f.write(loop[i : i + chunk])
    size_kb = OUT_OGG.stat().st_size / 1024.0
    print(f"Wrote {OUT_OGG} ({size_kb:.1f} KiB, {len(loop)} samples, {len(loop)/SR:.4f}s)")


if __name__ == "__main__":
    main()

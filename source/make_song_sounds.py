"""Song mode sound set: every sound the song mode board uses, as individual files.

Key of C, 120 BPM dance groove, 4-bar loop F | C | G | C (8 s). Same instruments as song_mode_demo.wav.
Writes to ../sounds/:
  1_song-layers/     five 8 s loops that stack in time (melody hook, hi-hats, kick + bass, clap, chord stabs)
  2_player-piano/    every player move on piano
  3_player-guitar/   every player move on guitar
  4_shared/          sounds that aren't tied to one instrument (first-move crash, swap, reset)
  demos/             song_mode_demo.wav (55 s walkthrough)
Run from this folder:  python3 make_song_sounds.py
"""
import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sounds")
rng = np.random.default_rng(11)
secs = lambda s: int(round(s * SR))
hz = lambda m: 440 * 2 ** ((m - 69) / 12)

BPM = 120
BEAT = 60 / BPM
E8, S16, BAR = BEAT / 2, BEAT / 4, 4 * BEAT
LOOP = 4 * BAR
PROG = ["F", "C", "G", "C"]
CH = {"F": [53, 57, 60], "C": [48, 52, 55], "G": [43, 47, 50]}
ROOT = {"F": 41, "C": 36, "G": 43}
NOTE = {"C": 72, "D": 74, "E": 76, "G": 79, "A": 81}
STEPS = ["C", "D", "E", "G", "A"]   # C pentatonic: fits every chord
MEL = [("C", 0), ("E", 2), ("G", 4), ("E", 6), ("G", 8), ("E", 10), ("D", 12), ("C", 14),
       ("D", 16), ("B", 18), ("D", 20), ("G", 22), ("C", 24), ("E", 26), ("C", 28)]


# ---------------------------------------------------------------- helpers
def filt(x, kind, f, order=4):
    return sosfilt(butter(order, f, btype=kind, fs=SR, output="sos"), x)


def stereo(n):
    return np.zeros((n, 2))


def pan(x, p):
    p = np.clip(p, -1, 1)
    return np.stack([x * np.cos((p + 1) * np.pi / 4), x * np.sin((p + 1) * np.pi / 4)], axis=1)


def place(buf, x, t, wrap=False):
    i = secs(t)
    if x.ndim == 1:
        x = pan(x, 0)
    if wrap:
        idx = (np.arange(len(x)) + i) % len(buf)
        np.add.at(buf, idx, x)
        return
    j = min(len(buf), i + len(x))
    if j > i:
        buf[i:j] += x[: j - i]


def reverb(st, rt=1.2, wet=0.18, circular=False):
    n = secs(rt)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt)
    ir = filt(ir, "lowpass", 7000)
    ir /= np.sqrt(np.sum(ir ** 2))
    out = st.copy()
    for c in range(2):
        if circular:
            y = fftconvolve(np.tile(st[:, c], 2), ir)[len(st): 2 * len(st)]
        else:
            y = fftconvolve(st[:, c], ir)[: len(st)]
        out[:, c] = st[:, c] * (1 - wet) + y * wet * 1.5
    return out


def fade(x, a=0.005, b=0.05):
    x = x.copy()
    na, nb = secs(a), secs(b)
    if na:
        x[:na] *= np.linspace(0, 1, na)[:, None]
    if nb:
        x[-nb:] *= np.linspace(1, 0, nb)[:, None]
    return x


def save(rel, x, peak_db=-3, norm=True):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if x.ndim == 1:
        x = pan(x, 0)
    if norm:
        x = x / (np.max(np.abs(x)) + 1e-12) * 10 ** (peak_db / 20)
    wavfile.write(path, SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return x


# ---------------------------------------------------------------- instruments
def piano(m, dur=1.6, amp=1.0):
    f = hz(m); n = secs(dur); t = np.arange(n) / SR
    x = np.zeros(n)
    for k, a in enumerate([1.0, 0.55, 0.3, 0.18, 0.1, 0.06], start=1):
        fk = f * k * (1 + 0.0004 * k * k)
        if fk < SR / 2 - 500:
            x += a * np.sin(2 * np.pi * fk * t) * np.exp(-t * (1.2 + 0.9 * k))
    x += 0.15 * filt(rng.standard_normal(n), "highpass", 2000) * np.exp(-t / 0.004)
    x *= np.minimum(t / 0.002, 1) * np.minimum((dur - t) / 0.05, 1)
    return x * amp / 2.0


def guitar(m, dur=1.8, amp=1.0, bright=0.5):
    f = hz(m); n = secs(dur); N = int(SR / f)
    buf = rng.uniform(-1, 1, N) * (0.5 + 0.5 * bright)
    out = np.zeros(n)
    for i in range(n):
        j = i % N
        out[i] = buf[j]
        buf[j] = 0.996 * 0.5 * (buf[j] + buf[(j + 1) % N])
    out = filt(out, "highpass", 70, 2)
    t = np.arange(n) / SR
    return out / (np.max(np.abs(out)) + 1e-9) * amp * 0.7 * np.minimum((dur - t) / 0.05, 1)


INST = {"piano": piano, "guitar": guitar}


def chord(inst, midis, amp=1.0, gap=None, dur=2.2):
    gap = (0.025 if inst == "guitar" else 0.0) if gap is None else gap
    x = np.zeros(secs(dur + 0.3))
    for i, m in enumerate(midis):
        s_ = INST[inst](m, dur, amp)
        o = secs(i * gap)
        x[o:o + len(s_)] += s_
    return x


def bell(m, dur=1.4, amp=1.0):
    f = hz(m); t = np.arange(secs(dur)) / SR
    x = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-d * t) for r, a, d in [(1, 1, 2.2), (2.76, 0.25, 5), (5.4, 0.08, 8)])
    return x * np.minimum(t / 0.003, 1) * amp


def hat(amp=1.0):
    n = secs(0.08); t = np.arange(n) / SR
    return filt(rng.standard_normal(n), "highpass", 7000) * np.exp(-t / 0.018) * amp * 0.5


def snare(amp=1.0):
    n = secs(0.3); t = np.arange(n) / SR
    x = filt(rng.standard_normal(n), "bandpass", [1200, 7000], 2) * np.exp(-t / 0.07) * 0.8
    return (x + np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.05) * 0.6) * amp


def kick(amp=1.0):
    n = secs(0.4); t = np.arange(n) / SR
    f = 45 + 70 * np.exp(-t / 0.035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.16) * amp


def bass(m, dur=0.55, amp=1.0):
    f = hz(m); n = secs(dur); t = np.arange(n) / SR
    saw = 2 * ((f * t) % 1) - 1
    x = filt(saw, "lowpass", 500) * 0.6 + np.sin(2 * np.pi * f * t) * 0.7
    return x * np.minimum(t / 0.005, 1) * np.exp(-t / 0.35) * amp


def pad(ch, dur, amp=1.0):
    n = secs(dur); t = np.arange(n) / SR
    x = np.zeros(n)
    for m in ch:
        for d in (-0.15, 0.15):
            x += np.sin(2 * np.pi * hz(m + 12) * (1 + d / 100) * t) + 0.3 * np.sin(4 * np.pi * hz(m + 12) * t)
    return x * np.minimum(t / 0.25, 1) * np.minimum((dur - t) / 0.3, 1) * amp / 6


def crash(amp=1.0):
    n = secs(2.5); t = np.arange(n) / SR
    return filt(filt(rng.standard_normal(n), "highpass", 3500), "lowpass", 12000) * np.exp(-t / 0.8) * amp * 0.35


def thump(amp=1.0, dur=0.8):
    n = secs(dur); t = np.arange(n) / SR
    f = 38 + 60 * np.exp(-t / 0.06)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.3) * amp


# ---------------------------------------------------------------- 1. song layers (8 s loops at 120 BPM, stack in time)
def pluck(m, dur=0.35, amp=1.0, cut=2600):
    """Short bright synth pluck for the hook and the chord stabs."""
    f = hz(m); n = secs(dur); t = np.arange(n) / SR
    x = sum(2 * ((f * d * t) % 1) - 1 for d in (0.996, 1.0, 1.004)) / 3
    x = filt(x, "lowpass", cut, 2)
    return x * np.minimum(t / 0.003, 1) * np.exp(-t / (dur / 3)) * amp


def clap(amp=1.0):
    n = secs(0.3); t = np.arange(n) / SR
    env = sum(np.exp(-np.maximum(t - d, 0) / 0.007) * (t >= d) for d in (0, .011, .022)) + .6 * np.exp(-t / .09)
    x = filt(rng.standard_normal(n), "bandpass", [900, 6000], 2) * env
    return x / np.max(np.abs(x)) * amp + .4 * snare(amp)


def open_hat(amp=1.0):
    n = secs(0.2); t = np.arange(n) / SR
    return filt(rng.standard_normal(n), "highpass", 6500) * np.exp(-t / 0.06) * amp * 0.5


HOOK = {0: [(0, 72), (3, 69), (6, 72), (10, 77), (12, 76)],      # F bar   (16th-note slot, midi)
        1: [(0, 72), (3, 67), (6, 72), (10, 76), (12, 74)],      # C bar
        2: [(0, 74), (3, 71), (6, 74), (10, 79), (12, 77)],      # G bar
        3: [(0, 76), (3, 72), (6, 67), (10, 72), (12, 74)]}      # C bar
print("1_song-layers")
n = secs(LOOP)
lay = {k: stereo(n) for k in ["1_melody-hook", "2_hi-hats", "3_kick-and-bass", "4_clap", "5_chord-stabs"]}
for b, c in enumerate(PROG):
    bt = b * BAR
    for k in range(16):
        tt = bt + k * S16
        if k % 4 == 0:                                                     # four on the floor
            place(lay["3_kick-and-bass"], np.pad(kick(1.0), (0, 0)), tt, wrap=True)
        if k % 4 == 2:                                                     # offbeat: open hat + pumping bass
            place(lay["2_hi-hats"], pan(open_hat(1.0), 0.25), tt, wrap=True)
            place(lay["3_kick-and-bass"], bass(ROOT[c] + (12 if k == 6 or k == 14 else 0), 0.22, 0.9), tt, wrap=True)
        elif k % 2 == 1:
            place(lay["2_hi-hats"], pan(hat(0.45), -0.25), tt, wrap=True)
    for beat in (1, 3):
        place(lay["4_clap"], pan(clap(0.9), -0.05), bt + beat * BEAT, wrap=True)
    for k in (0, 3, 6, 10):                                                # syncopated house stabs
        st = sum(pluck(m + 12, 0.28, 0.5, 3000) for m in CH[c] + [CH[c][0] + 12])
        place(lay["5_chord-stabs"], pan(st, 0), bt + k * S16, wrap=True)
    for k, m in HOOK[b]:
        place(lay["1_melody-hook"], pan(pluck(m, 0.4, 0.9, 3500) + 0.35 * bell(m + 12, 0.4, 0.5), 0.15), bt + k * S16, wrap=True)
LVL = {"1_melody-hook": -8, "2_hi-hats": -10, "3_kick-and-bass": -6, "4_clap": -8, "5_chord-stabs": -11}
for k, x in lay.items():
    save(f"1_song-layers/{k}_loop.wav", reverb(x, 1.0, 0.12, circular=True), LVL[k])

# ---------------------------------------------------------------- 2-3. player sounds, one folder per instrument
for folder, inst in (("2_player-piano", "piano"), ("3_player-guitar", "guitar")):
    print(folder)
    off = 0 if inst == "piano" else -12
    p = -0.3 if inst == "piano" else 0.3
    lift = 0 if inst == "piano" else 3          # guitar plucks peak fast and read quieter; even them out
    for i, nm in enumerate(STEPS, start=1):
        save(f"{folder}/step_note-{i}-{nm}.wav", fade(pan(INST[inst](NOTE[nm] + off, 1.6, 0.8), p), 0, 0.1), -6 + lift)
        save(f"{folder}/tap_note-{i}-{nm}.wav", fade(pan(INST[inst](NOTE[nm] + off, 1.6, 0.8), p), 0, 0.1), -10 + lift)   # a tap = a softer step
        x = chord(inst, [ROOT[c] + 12 + d for d in (0, 7, 12)], 1.0, 0.012)
        x[: secs(0.8)] += thump(0.9)
        x[: secs(0.55)] += bass(ROOT[c], 0.55, 0.8)
        save(f"{folder}/jump_hit-{i}-{c}.wav", fade(pan(x, p), 0, 0.2), -2)
    SCALE = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84]     # spin: one C-major scale note per 20 degrees, from C5
    for deg in (80, 180, -80, -180):                                         # turn right = up the scale, turn left = down
        steps, d, at = abs(deg) // 20, (1 if deg > 0 else -1), 7
        x = np.zeros(secs(steps * 0.09 + 1.9))
        for k in range(steps):
            at += d
            at = at - 7 if at >= len(SCALE) else at + 7 if at < 0 else at
            s_ = INST[inst](SCALE[at] + off, 1.8, 0.8 if k == steps - 1 else 0.55)
            o = secs(k * 0.09)
            x[o:o + len(s_)] += s_
        save(f"{folder}/spin_{'right' if deg > 0 else 'left'}-{abs(deg)}deg_{steps}-notes-{'up' if deg > 0 else 'down'}.wav", fade(pan(x, p), 0, 0.2), -3 + lift)
    def glide(steps):                                                        # slide: one held note bends `steps` scale notes, then settles in tune
        smidi = lambda i: 60 + 12 * (i // 7) + [0, 2, 4, 5, 7, 9, 11][i % 7]
        base, dur = 7, 1.6
        t = np.arange(secs(dur)) / SR
        k = np.clip(t / 0.7, 0, 1); e = np.where(k < .5, 2 * k * k, 1 - (-2 * k + 2) ** 2 / 2)
        x_ = base + steps * e
        lo = np.floor(x_).astype(int)
        m = np.array([smidi(i) for i in lo]) + (np.array([smidi(i + 1) for i in lo]) - np.array([smidi(i) for i in lo])) * (x_ - lo) + off
        f = 440 * 2 ** ((m - 69) / 12)
        if inst == "guitar": f = f * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        if inst == "piano":
            y = .5 * np.sin(ph) + .08 * (2 / np.pi) * np.arcsin(np.sin(2 * ph)) + .05 * np.sin(3 * ph)
        else:
            saw = 2 * ((ph / (2 * np.pi)) % 1) - 1
            y = filt(.22 * saw + .08 * np.sign(np.sin(ph * 1.003)), "low", 2200)
        a = np.minimum(1, t / 0.03) * np.where(t < 1.0, 1, np.exp(-(t - 1.0) / 0.18))
        return y * a
    save(f"{folder}/slide_forward_glide-up-3-notes.wav", fade(pan(glide(3), p), 0, 0.1), -4 + lift)
    save(f"{folder}/slide_back_glide-down-3-notes.wav", fade(pan(glide(-3), p), 0, 0.1), -4 + lift)
    CLd = [60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84]
    rate = lambda h: .6 + 12 * h * h                                          # notes per second from foot height (same as the board)
    for name, h0 in (("from-high", 0.9), ("from-middle", 0.5)):              # foot down: notes step down and space out, end on low C
        dur = .3 + 1.5 * h0
        x = np.zeros(secs(dur + 1.6)); tt, k = 0.0, 0
        while tt < dur:
            h = h0 * (1 - tt / dur); idx = round(h * (len(CLd) - 1))
            s_ = INST[inst](CLd[max(0, idx - k % 2)] + off, 0.9, .25 + .35 * h); o = secs(tt); x[o:o + len(s_)] += s_[: len(x) - o]
            k += 1; tt += 1 / rate(h)
        s_ = INST[inst](CLd[0] + off, 1.5, .45); o = secs(dur); x[o:o + len(s_)] += s_[: len(x) - o]
        save(f"{folder}/foot-down_descent-{name}.wav", fade(pan(x, p), 0, .3), -4)
    def sweep_notes(direction, h=0.5):                                       # leg swing: forward = run up, back = run down
        c = round(h * (len(CLd) - 1)); ns = CLd[max(0, c - 2): min(len(CLd), c + 4)]
        return ns if direction > 0 else ns[::-1]
    for name, d in (("up", 1), ("down", -1)):
        ns = sweep_notes(d); x = np.zeros(secs(1.6))
        gap = 0.03 if inst == "guitar" else 0.06
        for i, m in enumerate(ns):
            s_ = INST[inst](m + off, 1.2, .55 * (1.1 if i == len(ns) - 1 else .8)); o = secs(i * gap); x[o:o + len(s_)] += s_[: len(x) - o]
        save(f"{folder}/swing_sweep-{name}.wav", fade(pan(x, p), 0, .2), -4)
    half = 1 / 3.0; x = np.zeros(secs(4.0)); d, tt = 1, 0.0                  # fast swinging, back and forth for 4 s
    while tt < 3.6:
        ns = sweep_notes(d); gap = 0.03 if inst == "guitar" else half * .7 / len(ns)
        for i, m in enumerate(ns):
            s_ = INST[inst](m + off, .8, .5); o = secs(tt + i * gap); x[o:o + len(s_)] += s_[: len(x) - o]
        d *= -1; tt += half
    save(f"{folder}/swing_fast-example.wav", fade(pan(x, p), 0, .3), -4)
    ring_m = 67 if inst == "guitar" else 79
    x = np.zeros(secs(2.5 + 1.5))
    for k in range(int(2.5 / E8)):
        s_ = INST[inst](ring_m, 0.8, 0.35)
        o = secs(k * E8)
        x[o:o + len(s_)] += s_
    save(f"{folder}/pose_ring-loop.wav", pan(x[: secs(2.5)], p), -9 + lift)
    x = np.zeros(secs(3.5))
    for k in range(int(2 / S16)):
        q = k * S16 / 2
        s_ = INST[inst](ring_m, 0.6, 0.35 + 0.65 * q)
        o = secs(k * S16)
        x[o:o + len(s_)] += s_
        if q > 0.4:
            s2 = INST[inst](ring_m + 12, 0.5, 0.3 * q)
            x[o:o + len(s2)] += s2
    save(f"{folder}/pose_plus-spin_crescendo.wav", fade(pan(x, p), 0, 0.3), -3 + lift)

# ---------------------------------------------------------------- 4. shared
print("4_shared")
x = np.zeros(secs(1.8))
for k in range(3):
    o = secs(k * 2 * E8)
    s_ = bass(36, 0.5, 1.4) + thump(0.6, 0.5)
    x[o:o + len(s_)] += s_
save("4_shared/pose_plus-jump_doom-doom.wav", fade(pan(x, 0), 0, 0.2), -8)
save("4_shared/first-new-move_crash.wav", fade(pan(crash(1.0), 0), 0, 0.3), -8)
x = np.zeros(secs(2.4))
for i, m in enumerate([60, 64, 67, 72, 76]):
    s_ = piano(m, 0.9, 0.5); o = secs(i * 0.06); x[o:o + len(s_)] += s_
g = chord("guitar", [52, 55, 60, 64], 0.6, 0.04, 1.8); o = secs(0.3); x[o:o + len(g)] += g[: len(x) - o]
save("4_shared/touch-shoes_swap.wav", fade(reverb(pan(x, 0), 1.2, 0.2), 0, 0.3), -4)
x = bell(84, 1.6, 0.5) + bell(88, 1.6, 0.4) + bell(91, 1.6, 0.35)
save("4_shared/reset_everyone-agreed.wav", fade(reverb(pan(x, 0), 1.6, 0.3), 0, 0.3), -6)

# ---------------------------------------------------------------- foot-up build (the longer the leg stays up, the more it grows)
print("foot-up build")
DUR = 9.0
CL = [60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84]
n = secs(DUR); t = np.arange(n) / SR; pr = t / DUR
sw = np.zeros(n)
for m, s0, a in ((36, 0, .5), (48, 1 / 3, .35), (43, 2 / 3, .35)):          # low C, then + C3, then + G2
    g = np.clip((pr - s0) / .25, 0, 1) ** 1.5 * a
    sw += g * (np.sin(2 * np.pi * hz(m) * t) + .25 * np.sin(4 * np.pi * hz(m) * t))
sw *= (.05 + .95 * pr ** 1.6)
x = pan(sw, 0)
save("4_shared/foot-up_build_swell.wav", fade(reverb(x, 1.4, .2), .05, .3), -4)
L = 5.0; n = secs(L); t = np.arange(n) / SR
snap = lambda f: round(f * L) / L
sw = sum(a * (np.sin(2 * np.pi * snap(hz(m)) * t) + .25 * np.sin(4 * np.pi * snap(hz(m)) * t)) for m, a in ((36, .5), (48, .35), (43, .35)))
save("4_shared/foot-up_top_hold-loop.wav", reverb(pan(sw, 0), 1.4, .2, circular=True), -4)
for folder, inst in (("2_player-piano", "piano"), ("3_player-guitar", "guitar")):
    off = 0 if inst == "piano" else -12
    p_ = -0.3 if inst == "piano" else 0.3
    x = np.zeros(secs(DUR + 1.5))
    tt, k = 0.0, 0
    while tt < DUR:
        q = tt / DUR
        m = CL[min(len(CL) - 1, int(q * len(CL)) + k % 2)]
        s_ = INST[inst](m + off, 1.0, .22 + .4 * q); o = secs(tt); x[o:o + len(s_)] += s_[: len(x) - o]
        k += 1; tt += 1 / (1.5 + 6.5 * q * q)
    save(f"{folder}/foot-up_build_climb.wav", fade(pan(x, p_), 0, .4), -3)
    tt_ = np.arange(secs(4.0)) / SR                                          # at the peak: one note, struck then held
    top_note = INST[inst](CL[-1] + off, 4.0, .7) + .18 * np.sin(2 * np.pi * hz(CL[-1] + off) * tt_) * np.minimum(tt_ / .3, 1)
    save(f"{folder}/foot-up_top_held-note.wav", fade(pan(top_note, p_), 0, .3), -4)
print("done")

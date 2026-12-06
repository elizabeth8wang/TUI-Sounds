"""Song mode demo: renders the 55 s example session from the timeline (Song mode tab) to audio.

Song: key of C, 96 BPM, 4-bar loop F | C | G | C (10 s), parts from Cass's board:
  soft melody (stand-together beat), hi-hat, bass F/C/G (+ soft kick), snare, chords F/C/G.
Player A = piano, Player B = guitar (swap at 36 s).
"""
import sys
import numpy as np

import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "archive", "source"))   # shared synth helpers (jungle_lib.py)
from jungle_lib import SR, secs, place, fade, reverb, highpass, lowpass, bandpass, save, pan_mono, stereo  # noqa: E402

rng = np.random.default_rng(7)
BPM = 96
BEAT = 60 / BPM
E8 = BEAT / 2
S16 = BEAT / 4
BAR = 4 * BEAT
CH = {"F": [53, 57, 60], "C": [48, 52, 55], "G": [43, 47, 50]}   # F3 A3 C4 / C3 E3 G3 / G2 B2 D3
PROG = ["F", "C", "G", "C"]
ROOT = {"F": 41, "C": 36, "G": 43}                                # F2 C2 G2
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
NOTE = {"B": 71, "C": 72, "D": 74, "E": 76, "G": 79}


# ---------------------------------------------------------------- instruments
def piano(m, dur=1.6, amp=1.0):
    f = hz(m); n = secs(dur); t = np.arange(n) / SR
    x = np.zeros(n)
    for k, a in enumerate([1.0, 0.55, 0.3, 0.18, 0.1, 0.06], start=1):
        fk = f * k * (1 + 0.0004 * k * k)
        if fk < SR / 2 - 500:
            x += a * np.sin(2 * np.pi * fk * t) * np.exp(-t * (1.2 + 0.9 * k))
    x += 0.15 * highpass(rng.standard_normal(n), 2000) * np.exp(-t / 0.004)
    return x * np.minimum(t / 0.002, 1) * amp / 2.0


def guitar(m, dur=1.8, amp=1.0, bright=0.5):
    """Karplus-Strong plucked string."""
    f = hz(m); n = secs(dur); N = int(SR / f)
    buf = rng.uniform(-1, 1, N) * (0.5 + 0.5 * bright)
    buf = np.convolve(buf, [0.5, 0.5], "same")
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % N]
        j = (i + 1) % N
        buf[i % N] = 0.996 * 0.5 * (buf[i % N] + buf[j])
    out = highpass(out, 70)
    return out / (np.max(np.abs(out)) + 1e-9) * amp * 0.7


def strum(chord_midis, instr, amp=1.0, gap=0.025):
    x = np.zeros(secs(2.4))
    for i, m in enumerate(chord_midis):
        s_ = instr(m, 2.0, amp * (0.8 + 0.2 * (i == 0)))
        o = secs(i * gap)
        x[o:o + len(s_)] += s_
    return x


def bell(m, dur=1.4, amp=1.0):
    f = hz(m); t = np.arange(secs(dur)) / SR
    x = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-d * t) for r, a, d in [(1, 1, 2.2), (2.76, 0.25, 5), (5.4, 0.08, 8)])
    return x * np.minimum(t / 0.003, 1) * amp


def hat(amp=1.0):
    n = secs(0.08); t = np.arange(n) / SR
    return highpass(rng.standard_normal(n), 7000) * np.exp(-t / 0.018) * amp * 0.5


def snare(amp=1.0):
    n = secs(0.3); t = np.arange(n) / SR
    x = bandpass(rng.standard_normal(n), 1200, 7000) * np.exp(-t / 0.07) * 0.8
    x += np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.05) * 0.6
    return x * amp


def kick(amp=1.0):
    n = secs(0.4); t = np.arange(n) / SR
    f = 45 + 70 * np.exp(-t / 0.035)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.16) * amp


def bass(m, dur=0.55, amp=1.0):
    f = hz(m); n = secs(dur); t = np.arange(n) / SR
    saw = 2 * ((f * t) % 1) - 1
    x = lowpass(saw, 500) * 0.6 + np.sin(2 * np.pi * f * t) * 0.7
    return x * np.minimum(t / 0.005, 1) * np.exp(-t / 0.35) * amp


def pad(chord, dur, amp=1.0):
    n = secs(dur); t = np.arange(n) / SR
    x = np.zeros(n)
    for m in chord:
        for d in (-0.15, 0.15):
            x += np.sin(2 * np.pi * hz(m + 12) * (1 + d / 100) * t) + 0.3 * np.sin(4 * np.pi * hz(m + 12) * t)
    env = np.minimum(t / 0.25, 1) * np.minimum((dur - t) / 0.3, 1)
    return x * env * amp / 6


def crash(amp=1.0):
    n = secs(2.5); t = np.arange(n) / SR
    return lowpass(highpass(rng.standard_normal(n), 3500), 12000) * np.exp(-t / 0.8) * amp * 0.35


def thump(amp=1.0):
    n = secs(0.8); t = np.arange(n) / SR
    f = 38 + 60 * np.exp(-t / 0.06)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.3) * amp


# ---------------------------------------------------------------- render
T = 60.0
n = secs(T)
layers = {k: np.zeros((n, 2)) for k in ["melody", "hat", "bass", "snare", "chords"]}
players = np.zeros((n, 2))

MEL = [("C", 0), ("E", 2), ("G", 4), ("E", 6), ("G", 8), ("E", 10), ("D", 12), ("C", 14),
       ("D", 16), ("B", 18), ("D", 20), ("G", 22), ("C", 24), ("E", 26), ("C", 28)]   # 8th-note slots in a 4-bar loop
t0 = 0.0
while t0 < T:
    for b, chname in enumerate(PROG):
        bt = t0 + b * BAR
        if bt >= T:
            break
        for e in range(8):
            place(layers["hat"], pan_mono(hat(0.9 if e % 2 == 0 else 0.55), 0.3), bt + e * E8)
        for beat in (0, 2):
            place(layers["bass"], pan_mono(bass(ROOT[chname], 0.6), 0), bt + beat * BEAT)
            place(layers["bass"], pan_mono(kick(0.7), 0), bt + beat * BEAT)
        place(layers["bass"], pan_mono(bass(ROOT[chname] + 12, 0.3, 0.6), 0), bt + 3.5 * BEAT)
        for beat in (1, 3):
            place(layers["snare"], pan_mono(snare(0.8), -0.1), bt + beat * BEAT)
        place(layers["chords"], pan_mono(pad(CH[chname], BAR, 1.0), 0), bt)
    for nm, slot in MEL:
        if t0 + slot * E8 < T:
            place(layers["melody"], pan_mono(bell(NOTE[nm] - 12, 1.2, 0.8), 0.15), t0 + slot * E8)
    t0 += 4 * BAR

# --- layer gains over time (100 Hz control)
CR = 100
tc = np.arange(int(T * CR)) / CR
def ramp(on, val=1.0):
    return np.where(tc >= on, val, 0.0)
master = np.ones_like(tc)
master[(tc >= 12) & (tc < 13)] = np.linspace(1, 0, CR)[: ((tc >= 12) & (tc < 13)).sum()]
master[(tc >= 13) & (tc < 14)] = 0
master[(tc >= 14) & (tc < 14.5)] = np.linspace(0, 1, ((tc >= 14) & (tc < 14.5)).sum())
master[(tc >= 52) & (tc < 54)] = np.linspace(1, 0, ((tc >= 52) & (tc < 54)).sum())
master[tc >= 54] = 0
g_mel = np.clip(0.15 + 0.85 * tc / 8, 0, 1)
g = {"melody": g_mel, "hat": ramp(8), "bass": ramp(22), "snare": ramp(30), "chords": ramp(38)}
mix = np.zeros((n, 2))
for k, arr in g.items():
    curve = np.interp(np.arange(n) / SR, tc, arr * master)
    mix += layers[k] * curve[:, None] * {"melody": 1.0, "hat": 0.5, "bass": 0.8, "snare": 0.6, "chords": 0.55}[k]

# new song after reset: soft melody again, quiet and growing
for nm, slot in MEL[:8]:
    tt = 54.5 + slot * E8
    if tt < T:
        place(mix, pan_mono(bell(NOTE[nm] - 12, 1.2, 0.8) * (0.15 + 0.1 * slot / 14), 0.15), tt)


def q(t, grid=E8):
    return round(t / grid) * grid


A, B = -0.45, 0.45
# 24 s: A foot up = BIG piano F chord + crash
place(players, pan_mono(strum([53, 57, 60, 65, 69], piano, 1.2, 0.0), A), q(24))
place(players, pan_mono(crash(0.9), A + 0.2), q(24))
# 27-29 s: A steps -> piano C D E
for t, nm in zip((27, 28, 29), "CDE"):
    place(players, pan_mono(piano(NOTE[nm], 1.4, 0.8), A), q(t))
# 31 s: B foot up = BIG guitar C chord
place(players, pan_mono(strum([48, 52, 55, 60, 64], guitar, 1.0), B), q(31))
place(players, pan_mono(crash(0.8), B - 0.2), q(31))
# 33 s: B jump = BIG guitar G hit + low thump
place(players, pan_mono(strum([43, 50, 55, 59], guitar, 1.0, 0.012), B), q(33))
place(players, pan_mono(thump(1.0), 0), q(33))
# 36 s: touch swap flourish (piano up-run + guitar strum up)
for i, m in enumerate([60, 64, 67, 72, 76]):
    place(players, pan_mono(piano(m, 0.9, 0.5), A + 0.18 * i), q(36) + i * 0.06)
place(players, pan_mono(strum([52, 55, 60, 64], guitar, 0.6, 0.04), -A), q(36) + 0.3)
# 40-49 s: A (now guitar) pose ring: repeated G4
t = q(40)
while t < 49:
    if t < 42:
        a, step, oct_ = 0.35, E8, False
    elif t < 44:
        p = (t - 42) / 2
        a, step, oct_ = 0.35 + 0.65 * p, S16, p > 0.4                    # crescendo during spin
    else:
        a, step, oct_ = 0.45, E8, False
    place(players, pan_mono(guitar(67, 0.6, a, 0.7), A), t)
    if oct_:
        place(players, pan_mono(guitar(79, 0.5, a * 0.6, 0.8), A + 0.1), t)
    t += step
# 45-47 s: jumps during the pose -> doom doom bass pulses
for tt in (45, 45 + 2 * E8, 45 + 4 * E8):
    place(players, pan_mono(bass(36, 0.5, 1.4) + thump(0.6)[: secs(0.5)], 0), q(tt))
# 50-52 s: 5 taps each (soft ticks), reset at 52
for p_, pan in ((0, A), (1, B)):
    for i in range(5):
        tick = piano(96, 0.15, 0.25)
        place(players, pan_mono(tick, pan), 50 + i * 0.38 + p_ * 0.12)
riser = bell(84, 1.2, 0.5) + bell(88, 1.2, 0.4) + bell(91, 1.2, 0.35)
place(players, pan_mono(riser, 0), 52.1)

mix += players
mix = reverb(mix, rng, 1.4, 0.16)
mix = mix / np.max(np.abs(mix)) * 10 ** (-1.5 / 20)
save(os.path.join(HERE, "..", "sounds", "demos", "song_mode_demo.wav"), fade(mix, 0.05, 1.5))

"""Tui Option 3, Music: two kids make music together over a backtrack. Orff Schulwerk style:
C major pentatonic (C D E G A), so any note from either kid sounds good with the other and with the backtrack.

  Kid A = low and rhythm: bass xylophone notes + drums.
  Kid B = high and melody: marimba notes, runs, arpeggios.
  Backtrack (two versions):
    groove: 96 BPM, a soft bordun (C+G) + a gentle mid-range ostinato + a quiet shaker. 4 bars = 10 s loop.
    drone:  the same bordun with no beat, for kids to set their own time.
Transitions designed in:
  * Steps walk through each kid's notes (A walks the bass, B walks up the scale).
  * Jump = A's big drum + B's mallet chord.  Run = A's drum roll + B's fast runs, both in time (1 bar loops).
  * Kick = A's clap / B's quick glissando up. If feet keep rising, B's glissando lands where B's feet-up
    arpeggio starts, and A's low note swells underneath.
  * Feet up = A's low note swells louder and fuller (with a drum roll) then holds; B's arpeggio climbs (few notes -> many) to the top and rolls there.
  * Pose = both sustain: soft pads on each kid's register (wizard fades up).
  * Touch = team-up: both instruments + pad play one big chord together (and, optionally, the wizard
    loop-records the last bar so the pair builds a song in layers).
Synthesized in-house (no licenses).
"""
import sys
import numpy as np

sys.path.insert(0, "../jungle")
from jungle_lib import *  # noqa: E402,F401

OUT = "."
R = lambda seed: np.random.default_rng(seed)
BPM = 96
BEAT = 60 / BPM          # 0.625 s
BAR = 4 * BEAT           # 2.5 s
LOOP = 4 * BAR           # 10 s
PENTA = [0, 2, 4, 7, 9]


def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def penta_notes(lo_midi, count):
    out, m = [], lo_midi
    while len(out) < count:
        if (m - 60) % 12 in PENTA:
            out.append(m)
        m += 1
    return out


A_NOTES = penta_notes(36, 5)   # C2 D2 E2 G2 A2
B_NOTES = penta_notes(72, 6)   # C5 D5 E5 G5 A5 C6
NOTE_NAME = {0: "C", 2: "D", 4: "E", 7: "G", 9: "A"}


def name(m):
    return f"{NOTE_NAME[m % 12]}{m // 12 - 1}"


# ------------------------------------------------------------------ instruments
def marimba(f, dur=1.4, amp=1.0, bright=1.0):
    """Wooden bar: fundamental + tuned 4th partial + a faint 10th, mallet click."""
    n = secs(dur)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.45)
    x += 0.35 * bright * np.sin(2 * np.pi * f * 3.99 * t) * np.exp(-t / 0.09)
    x += 0.08 * bright * np.sin(2 * np.pi * f * 9.9 * t) * np.exp(-t / 0.03)
    x *= np.minimum(t / 0.002, 1)
    return x * amp / 1.2


def bass_bar(f, dur=1.8, amp=1.0):
    """Bass xylophone: rounder, longer, a soft thump at the start."""
    n = secs(dur)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.7)
    x += 0.4 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.25)
    x += 0.15 * np.sin(2 * np.pi * 3.99 * f * t) * np.exp(-t / 0.06)
    x += 0.3 * np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.03)
    x *= np.minimum(t / 0.003, 1)
    return x * amp / 1.5


def kick_drum(rng, amp=1.0):
    n = secs(0.6)
    t = np.arange(n) / SR
    f = 45 + 80 * np.exp(-t / 0.04)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.18)
    x += 0.2 * lowpass(rng.standard_normal(n), 2000) * np.exp(-t / 0.006)
    return x * amp


def tom(rng, f0=110, amp=1.0, dur=0.5):
    n = secs(dur)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.35 * np.exp(-t / 0.05))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.16)
    x += 0.15 * bandpass(rng.standard_normal(n), 200, 2000) * np.exp(-t / 0.02)
    return x * amp


def clap(rng, amp=1.0):
    n = secs(0.35)
    t = np.arange(n) / SR
    noise = bandpass(rng.standard_normal(n), 900, 5000)
    env = np.zeros(n)
    for d in (0.0, 0.012, 0.024):  # three quick bursts = a clap
        env += np.exp(-np.maximum(t - d, 0) / 0.008) * (t >= d)
    env += 0.5 * np.exp(-t / 0.08)
    return noise * env / np.max(np.abs(noise * env)) * amp


def shaker(rng, amp=1.0):
    n = secs(0.09)
    x = highpass(rng.standard_normal(n), 5000) * np.hanning(n)
    return x / np.max(np.abs(x)) * amp


def pad(freqs, n, loop_s=None, detune=0.6):
    """Soft, warm sustained chord (detuned sines with a gentle second harmonic)."""
    t = np.arange(n) / SR
    snap = (lambda f: round(f * loop_s) / loop_s) if loop_s else (lambda f: f)
    L, Rr = np.zeros(n), np.zeros(n)
    for f in freqs:
        for k, a in ((1, 1.0), (2, 0.25)):
            L += a * np.sin(2 * np.pi * snap((f - detune) * k) * t)
            Rr += a * np.sin(2 * np.pi * snap((f + detune) * k) * t)
    st = np.stack([L, Rr], axis=1)
    return st / np.max(np.abs(st))


def loop_place(buf, x, t0, pan=0.0, gain=1.0):
    place(buf, x, t0, pan=pan, gain=gain, wrap=True)


def finish_loop(st, rng, rt=1.2, wet=0.18):
    return reverb(st, rng, rt, wet, lp=8000, circular=True)


print("Music sounds")
# ================================================================ backtracks (10 s, 4 bars, seamless)
rng = R(301)
n = secs(LOOP)
bordun = pad([hz(48), hz(55)], n, loop_s=LOOP) * 0.5           # C3 + G3 (Orff bordun)
groove = bordun.copy()
ost = [64, 67, 69, 67]                                         # E4 G4 A4 G4: gentle broken pattern
for bar in range(4):
    for b in range(4):
        tt = bar * BAR + b * BEAT
        loop_place(groove, marimba(hz(ost[b]), 1.0, 0.22, bright=0.6), tt, pan=0.25)
        loop_place(groove, shaker(rng, 0.08 if b % 2 else 0.12), tt + BEAT / 2, pan=-0.3)
    loop_place(groove, kick_drum(rng, 0.35), bar * BAR)       # soft pulse on beat 1 only
groove = finish_loop(groove, rng)
groove = save(f"{OUT}/music_backtrack_groove_loop.wav", norm_rms(groove, -27))

drone = bordun.copy()
t = np.arange(n) / SR
drone *= (0.8 + 0.2 * np.sin(2 * np.pi * (2 / LOOP) * t))[:, None]  # slow breathing, no beat
drone = finish_loop(drone, rng, 2.0, 0.3)
drone = save(f"{OUT}/music_backtrack_drone_loop.wav", norm_rms(drone, -28))

# ================================================================ Kid A: low + rhythm
print(" Kid A")
rng = R(311)
a_steps = []
for m in A_NOTES:
    x = pan_mono(bass_bar(hz(m), 1.8), -0.35)
    x = reverb(x, rng, 1.0, 0.15)
    a_steps.append(save(f"{OUT}/kidA_step_{name(m)}.wav", norm_peak(fade(x, 0, 0.3), -6), quiet=True))
print("  kidA_step_C2..A2.wav (5 notes)")

def big_boom(rng):
    """Kid A's jump: a big bass drum + floor tom + crash wash. No pitched bass note, so it is clearly
    a drum hit and not another step."""
    n = secs(2.2)
    t = np.arange(n) / SR
    f = 38 + 110 * np.exp(-t / 0.05)                           # deep kick with a long tail
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.45)
    x += 0.5 * lowpass(rng.standard_normal(n), 3000) * np.exp(-t / 0.012)   # beater smack
    ft = 70 * (1 + 0.5 * np.exp(-t / 0.06))                    # floor tom body
    x += 0.6 * np.sin(2 * np.pi * np.cumsum(ft) / SR) * np.exp(-t / 0.3)
    x += 0.35 * bandpass(rng.standard_normal(n), 150, 900) * np.exp(-t / 0.09)  # drum skin
    x = np.tanh(1.8 * x) / np.tanh(1.8)                        # gentle saturation = feels louder
    crash = highpass(rng.standard_normal(n), 3500) * np.exp(-t / 0.7) * np.minimum(t / 0.004, 1)
    return x, 0.22 * lowpass(crash, 11000)


aj = stereo(secs(2.6))
body, crash = big_boom(rng)
place(aj, body, 0.0, pan=-0.2)
place(aj, crash, 0.0, pan=-0.45)
aj = save(f"{OUT}/kidA_jump.wav", norm_peak(reverb(fade(aj, 0, 0.5), rng, 1.4, 0.18), -1))

ar = stereo(secs(BAR))                                         # 1-bar drum roll loop (16ths on toms)
for k in range(16):
    f0 = [98, 110, 131, 147][k % 4]
    loop_place(ar, tom(rng, f0, 0.55 + 0.25 * (k % 4 == 0), 0.3), k * BAR / 16, pan=-0.35 + 0.1 * (k % 2))
loop_place(ar, kick_drum(rng, 0.7), 0.0, pan=-0.2)
loop_place(ar, kick_drum(rng, 0.5), 2 * BEAT, pan=-0.2)
ar = save(f"{OUT}/kidA_run_loop.wav", norm_rms(finish_loop(ar, rng, 0.8, 0.12), -20))

ak = stereo(secs(1.2))
place(ak, clap(rng, 1.0), 0.0, pan=-0.3)
place(ak, tom(rng, 147, 0.5, 0.4), 0.0, pan=-0.3)
ak = save(f"{OUT}/kidA_kick.wav", norm_peak(reverb(ak, rng, 1.0, 0.25), -6))

DUR_A = 9.0                                                    # feet-up build: low note swells louder + fuller
n = secs(DUR_A)
tt = np.arange(n) / SR
p = tt / DUR_A
afb = stereo(n)
layers = [(hz(36), 0.0), (hz(48), 0.3), (hz(43), 0.6)]       # C2 from the start, + C3 at 1/3, + G2 at 2/3
for f0, start in layers:
    g = np.clip((p - start) / 0.25, 0, 1) ** 1.5
    tone = pad([f0], n, detune=0.4)
    afb += tone * g[:, None] * (1.0 if f0 == hz(36) else 0.7)
afb *= (0.08 + 0.92 * p ** 1.6)[:, None]                      # the crescendo: quiet -> loud
k, tk = 0, 0.0                                                  # timpani-style roll underneath, faster + louder
while tk < DUR_A:
    q = tk / DUR_A
    place(afb, tom(rng, 65, 0.15 + 0.75 * q ** 1.5, 0.6), tk, pan=-0.3 + 0.1 * (k % 2))
    tk += 0.5 - 0.42 * q                                       # 2 hits/s -> ~12 hits/s
    k += 1
afb = save(f"{OUT}/kidA_feetup_build.wav", norm_peak(reverb(afb, rng, 1.2, 0.18), -3))

HOLD = 5.0
af = pad([hz(36), hz(48), hz(43)], secs(HOLD), loop_s=HOLD)   # full chord held at the top (C2 + C3 + G2)
af = save(f"{OUT}/kidA_feetup_hold_loop.wav", norm_rms(pan_mono(af[:, 0], -0.3) + pan_mono(af[:, 1], -0.1), -17))

ap = pad([hz(36), hz(43)], secs(HOLD), loop_s=HOLD)             # pose: low C + G pad
ap = save(f"{OUT}/kidA_pose_pad_loop.wav", norm_rms(ap * np.array([1.0, 0.6]), -24))

# ================================================================ Kid B: high + melody
print(" Kid B")
rng = R(321)
b_steps = []
for m in B_NOTES:
    x = pan_mono(marimba(hz(m), 1.4), 0.35)
    x = reverb(x, rng, 1.0, 0.15)
    b_steps.append(save(f"{OUT}/kidB_step_{name(m)}.wav", norm_peak(fade(x, 0, 0.3), -7), quiet=True))
print("  kidB_step_C5..C6.wav (6 notes)")

bj = stereo(secs(2.0))
for m in (72, 79, 84):                                         # C5 + G5 + C6 struck together
    place(bj, marimba(hz(m), 2.0, 0.7), 0.0, pan=0.35)
place(bj, marimba(hz(60), 2.0, 0.5), 0.0, pan=0.35)
bj = save(f"{OUT}/kidB_jump.wav", norm_peak(reverb(bj, rng, 1.4, 0.2), -4))

br = stereo(secs(BAR))                                         # 1-bar run: 16ths up and down the scale
run_seq = penta_notes(72, 9)
seq = run_seq + run_seq[-2:0:-1]
for k in range(16):
    loop_place(br, marimba(hz(seq[k % len(seq)]), 0.6, 0.75), k * BAR / 16, pan=0.2 + 0.3 * np.sin(k / 16 * 2 * np.pi))
br = save(f"{OUT}/kidB_run_loop.wav", norm_rms(finish_loop(br, rng, 0.8, 0.12), -21))

bk = stereo(secs(1.5))                                         # quick glissando up an octave and a half
gl = penta_notes(72, 9)
for k, m in enumerate(gl):
    place(bk, marimba(hz(m), 0.8, 0.5 + 0.05 * k), 0.035 * k, pan=0.35)
bk = save(f"{OUT}/kidB_kick.wav", norm_peak(reverb(bk, rng, 1.0, 0.2), -6))

DUR = 9.0                                                      # feet-up build: few notes -> many, climbing
bfb = stereo(secs(DUR + 1.5))
grid = np.linspace(0, DUR, 3000)
cum = np.cumsum(1.0 + 7.0 * (grid / DUR) ** 2) * (DUR / 3000)
climb = penta_notes(76, 10)                                    # E5 .. up to A7 range
for k in range(int(cum[-1])):
    tt = float(np.interp(k + 0.3, cum, grid))
    p = tt / DUR
    idx = min(len(climb) - 1, int(p * len(climb)) + (k % 2))
    place(bfb, marimba(hz(climb[idx]), 1.0, 0.45 + 0.45 * p), tt, pan=0.35 + 0.2 * np.sin(k))
bfb = save(f"{OUT}/kidB_feetup_build.wav", norm_peak(reverb(fade(bfb, 0, 0.8), rng, 1.2, 0.2), -6))

bh = stereo(secs(BAR))                                         # top note rolled (fast repeated mallets on C7 + G6)
for k in range(32):
    loop_place(bh, marimba(hz(96 if k % 2 == 0 else 91), 0.4, 0.5), k * BAR / 32, pan=0.35 + 0.15 * ((-1) ** k))
bh = save(f"{OUT}/kidB_feetup_hold_loop.wav", norm_rms(finish_loop(bh, rng, 1.0, 0.2), -24))

bp = pad([hz(76), hz(79)], secs(HOLD), loop_s=HOLD)              # pose: E5 + G5 pad
bp = save(f"{OUT}/kidB_pose_pad_loop.wav", norm_rms(bp * np.array([0.6, 1.0]), -26))

# ================================================================ touch: team-up chord
rng = R(331)
team = stereo(secs(5.0))
tt = np.arange(secs(5.0)) / SR
envp = (1 - np.exp(-tt / 0.3)) * np.exp(-np.maximum(tt - 1.5, 0) / 1.4)
team += pad([hz(m) for m in (48, 55, 60, 64, 67, 74)], secs(5.0)) * envp[:, None] * 0.6   # C major add9
place(team, kick_drum(rng, 0.8), 0.0)
place(team, bass_bar(hz(36), 2.5, 0.8), 0.0, pan=-0.35)
for m in (72, 76, 79, 84):
    place(team, marimba(hz(m), 2.0, 0.55), 0.0, pan=0.35)
team = save(f"{OUT}/music_touch_teamup.wav", norm_peak(reverb(fade(team, 0, 1.0), rng, 1.8, 0.25), -4))

# ================================================================ previews over the groove backtrack
print("Previews")


def bed(seconds, track=None, g=1.0):
    track = groove if track is None else track
    reps = int(np.ceil(secs(seconds) / len(track)))
    return np.tile(track, (reps, 1))[: secs(seconds)] * g


def finish(x):
    pk = np.max(np.abs(x))
    return x * (10 ** (-2 / 20) / pk) if pk > 10 ** (-2 / 20) else x


def loopn(x, k):
    return np.tile(x, (k, 1))


save(f"{OUT}/music_preview_backtracks.wav", finish(np.vstack([bed(10.0), bed(10.0, drone)])))

pv = bed(10.0)                                                 # A walks the bass on beats, B answers off-beat
for k in range(8):
    place(pv, a_steps[[0, 2, 3, 4, 3, 2, 1, 0][k]], 0.0 + k * BEAT * 2)
    place(pv, b_steps[[0, 1, 2, 3, 4, 5, 4, 2][k]], BEAT + k * BEAT * 2)
save(f"{OUT}/music_preview_step.wav", finish(pv))

pv = bed(7.5)
place(pv, a_steps[0], 0.0); place(pv, b_steps[2], BEAT)
place(pv, aj, 2 * BEAT * 2); place(pv, bj, 2 * BEAT * 2 + 0.01)
save(f"{OUT}/music_preview_jump.wav", finish(pv))

pv = bed(12.5)
place(pv, a_steps[0], 0.0); place(pv, b_steps[0], BEAT)
place(pv, loopn(ar, 2), BAR); place(pv, loopn(br, 2), 3 * BAR)   # A runs, then B joins with runs
place(pv, ar, 3 * BAR)
save(f"{OUT}/music_preview_run.wav", finish(pv))

pv = bed(7.5)
for k in range(3):
    place(pv, ak, k * BAR); place(pv, bk, k * BAR + BAR / 2)
save(f"{OUT}/music_preview_kick.wav", finish(pv))

pv = bed(20.0)
place(pv, bk, 0.0)                                             # B kicks, feet keep rising...
place(pv, bfb, 0.3)
place(pv, afb, 0.3)                                            # ...A's low note swells louder underneath
place(pv, fade(loopn(af, 3)[: secs(10.7)], 0.3, 1.0), 9.3)     # ...and holds full at the top
place(pv, loopn(bh, 3), 9.3)
save(f"{OUT}/music_preview_kick_to_feetup.wav", finish(pv))

dur = 12.5
pv = bed(dur)
g = np.ones(secs(dur)); a_, b_ = secs(BAR), secs(4 * BAR)
g[a_:a_ + secs(1.0)] = np.linspace(1, 0.35, secs(1.0)); g[a_ + secs(1.0):b_] = 0.35
g[b_:b_ + secs(1.0)] = np.linspace(0.35, 1, secs(1.0))
pv *= g[:, None]
pads = (loopn(ap, 2) + loopn(bp, 2))[: secs(7.5)] * (np.minimum(np.linspace(0, 7.5, secs(7.5)) / 2.5, 1))[:, None]
place(pv, fade(pads, 0, 1.0), BAR)
save(f"{OUT}/music_preview_pose.wav", finish(pv))

pv = bed(10.0)
for k in range(4):
    place(pv, a_steps[[0, 3, 4, 3][k]], k * BEAT * 2); place(pv, b_steps[[2, 3, 4, 5][k]], BEAT + k * BEAT * 2)
place(pv, team, 2 * BAR)
save(f"{OUT}/music_preview_touch.wav", finish(pv))

# ================================================================ duet demo: two kids jamming (~50 s)
print("Duet demo")
rng = R(341)
demo = bed(55.0)
cur = 0.0
# bars 1-2: A walks the bass
for k in range(8):
    place(demo, a_steps[[0, 3, 0, 4, 0, 3, 2, 1][k]], cur + k * BEAT)
cur += 2 * BAR
# bars 3-4: B joins with answers
for k in range(8):
    place(demo, a_steps[[0, 3, 0, 4, 0, 3, 2, 1][k]], cur + k * BEAT)
    if k % 2 == 1:
        place(demo, b_steps[[0, 2, 3, 5][k // 2]], cur + k * BEAT + BEAT / 2)
cur += 2 * BAR
place(demo, aj, cur); place(demo, bj, cur); cur += BAR      # jump together
place(demo, loopn(ar, 2), cur); place(demo, loopn(br, 2), cur + BAR); cur += 3 * BAR   # run
place(demo, ak, cur); place(demo, bk, cur + BAR / 2); cur += BAR    # kicks
place(demo, bfb, cur)
place(demo, afb, cur)
place(demo, fade(loopn(af, 1)[: secs(3.5)], 0.3, 1.0), cur + 9.0)
place(demo, loopn(bh, 1), cur + 9.0); cur += 4 * BAR + BAR    # feet up
for k in range(4):
    place(demo, a_steps[[0, 3, 4, 3][k]], cur + k * BEAT * 2); place(demo, b_steps[[2, 3, 4, 5][k]], cur + BEAT + k * BEAT * 2)
cur += 2 * BAR
place(demo, team, cur); cur += 5.0
demo = demo[: secs(cur + 0.5)]
save(f"{OUT}/music_duet_demo.wav", finish(fade(demo, 0.3, 1.5)))
print(f"demo length {cur + 0.5:.1f} s")

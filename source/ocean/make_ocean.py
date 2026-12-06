"""Tui Option 2, Ocean / underwater theme: calm, muffled and slow. Every sound, previews, scene demo.
No twinkles or bells. Synthesized in-house (no licenses).

Transitions designed in:
  * Ambience: a deep sea hum with slow swells, a whale calling far away, bubbles now and then.
  * Step = soft squish on sand. Jump = a big muffled splash, then a slow sinking glide with bubbles.
  * Run = swimming fast: a low current rumble with stroke pulses and bubble trails; stopping = drifting to a halt.
  * Kick = a swim kick that pushes out a burst of bubbles; its last bubbles rise upward. If the feet keep
    rising, feet up starts with those same rising bubbles, so the kick carries them up to float.
  * Feet up = floating to the surface: bubbles rise (few -> many) and the muffled sea gets clearer as they
    near the surface; payoff = surfacing with a whale blowing nearby; swinging feet = bobbing on slow waves
    (the slower 3 s swing); feet down = sinking back under (it gets muffled again).
  * Pose = stillness: the sea hushes and a whale song drifts closer; moving again = the whale exhales and swims off.
  * Touch = a school of fish swirls between the kids as their feet get closer; contact = two whales call to each other.
"""
import sys
import numpy as np

sys.path.insert(0, "../jungle")
from jungle_lib import *  # noqa: E402,F401

OUT = "."
R = lambda seed: np.random.default_rng(seed)
MUFFLE = 1800  # Hz: the underwater 'muffled' ceiling


def stft_noise(rng, dur, fc_fn, bw_fn, lvl_fn, hop=256):
    N = 2048
    freqs = np.fft.rfftfreq(N, 1 / SR)
    win = np.hanning(N)
    nf = int(dur * SR / hop) + 1
    out = np.zeros((nf - 1) * hop + N)
    for i in range(nf):
        t = i * hop / SR
        mag = np.exp(-0.5 * (np.log2(np.maximum(freqs, 20) / fc_fn(t)) / bw_fn(t)) ** 2)
        mag[freqs < 30] = 0
        fr = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(freqs))), N) * win
        out[i * hop: i * hop + N] += fr * lvl_fn(t)
    out = out[N // 2: N // 2 + secs(dur)]
    return out / (np.max(np.abs(out)) + 1e-12)



def make_loop(raw_st, loop_s, xf_s=0.4):
    n, X = secs(loop_s), secs(xf_s)
    y = raw_st[:n].copy()
    fi = np.sqrt(np.linspace(0, 1, X))[:, None]
    y[:X] = raw_st[:X] * fi + raw_st[n:n + X] * np.sqrt(1 - fi ** 2)
    return y


def muffle(st, hz=MUFFLE):
    return np.stack([lowpass(st[:, c], hz, 4) for c in range(2)], axis=1)


def muffle_loop(st, hz=MUFFLE):
    """Muffle a loop without breaking its seam: filter two copies back to back, keep the second."""
    y = muffle(np.vstack([st, st]), hz)
    return y[len(st):]


def bubble(rng, f0=None, amp=1.0, dur=0.14):
    """Underwater bubble: a soft sine whose pitch rises as it forms (lower and rounder than a raindrop)."""
    f0 = f0 or rng.uniform(320, 1100)
    n = secs(dur)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.9 * t / dur)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (dur / 4)) * np.minimum(t / 0.003, 1)
    return x * amp


def bubbles(rng, dur, rate_fn, f_range=(320, 1100), rise=0.0, pan_fn=None, circular=False):
    """Bubbles placed by a rate curve; rise>0 makes later bubbles higher (bubbles rising to the surface)."""
    n = secs(dur)
    buf = stereo(n)
    grid = np.linspace(0, dur, 3000)
    cum = np.cumsum([rate_fn(g) for g in grid]) * (dur / 3000)
    k = 0
    while k + 0.5 < cum[-1]:
        tt = float(np.interp(k + 0.5, cum, grid)) + rng.uniform(-0.02, 0.02)
        lift = 1 + rise * tt / dur
        f0 = rng.uniform(*f_range) * lift
        pan = pan_fn(tt) if pan_fn else rng.uniform(-0.8, 0.8)
        place(buf, bubble(rng, f0, rng.uniform(0.3, 1.0)), tt % dur if circular else tt, pan=pan, wrap=circular)
        k += 1
    return buf


def sea_hum(rng, n, loop=True):
    """Deep, slowly swelling underwater drone."""
    t = np.arange(n) / SR
    L = n / SR
    low = circ_noise(n, rng, 25, 220, tilt=-1.2) if loop else lowpass(rng.standard_normal(n), 220)
    low = low / np.max(np.abs(low))
    sw_hz = (round(0.12 * L) / L) if loop else 0.12
    swell = 0.7 + 0.3 * np.sin(2 * np.pi * sw_hz * t)
    mid = circ_noise(n, rng, 200, 900, tilt=-1.0) if loop else bandpass(rng.standard_normal(n), 200, 900)
    mid = mid / np.max(np.abs(mid))
    return np.stack([low * swell + 0.15 * mid * (1 - swell + 0.3),
                     np.roll(low, n // 5) * swell + 0.15 * np.roll(mid, n // 3) * (1 - swell + 0.3)], axis=1)


def whale_call(rng, dur=2.6, f_lo=140, f_hi=360, shape="arc"):
    """Humpback-like moan: slow pitch glide with vibrato, a few soft harmonics."""
    n = secs(dur)
    t = np.arange(n) / SR
    p = t / dur
    if shape == "arc":
        f = f_lo + (f_hi - f_lo) * np.sin(np.pi * p) ** 1.3
    elif shape == "up":
        f = f_lo * (f_hi / f_lo) ** p
    else:  # down
        f = f_hi * (f_lo / f_hi) ** p
    f = f * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph) + 0.08 * np.sin(5 * ph)
    x *= np.sin(np.pi * p) ** 0.8
    x += 0.05 * lowpass(rng.standard_normal(n), 600) * np.sin(np.pi * p)
    return x / np.max(np.abs(x))


def whale_blow(rng):
    """A whale's exhale at the surface: a breathy burst."""
    n = secs(1.4)
    x = bandpass(rng.standard_normal(n), 200, 3500) * env_ad(n, 0.05, 0.4)
    return x / np.max(np.abs(x))


def stroke(rng, dur=0.5):
    """One swim stroke: a soft push of water (muffled thump + low swell)."""
    n = secs(dur)
    t = np.arange(n) / SR
    push = lowpass(rng.standard_normal(n), 500) * np.sin(np.pi * np.minimum(t / dur, 1)) ** 2
    th = thud(rng, 65, dur) * 0.35
    x = push / np.max(np.abs(push)) + th[:n]
    return x / np.max(np.abs(x))


def fish_flick(rng):
    """A small fish darting: a tiny soft flutter."""
    n = secs(0.12)
    x = bandpass(rng.standard_normal(n), 300, 1500) * np.hanning(n)
    return x / np.max(np.abs(x))


print("Ocean sounds")
# ================================================================ ambience (12 s loop)
rng = R(201)
L = 12.0
n = secs(L)
amb = sea_hum(rng, n) * 0.9
place(amb, whale_call(rng, 3.0, 120, 260, "arc"), 2.0, pan=-0.6, gain=0.18, wrap=True)
place(amb, whale_call(rng, 2.2, 160, 220, "down"), 7.6, pan=0.5, gain=0.12, wrap=True)
amb += bubbles(rng, L, lambda t: 0.6 if (4.5 < t < 5.5 or 9.8 < t < 10.6) else 0.08, circular=True) * 0.25
amb = reverb(amb, rng, 3.0, 0.4, lp=1500, circular=True)
amb = muffle_loop(amb, 2000)
amb = save(f"{OUT}/ocean_ambience_loop.wav", norm_rms(amb, -29))

# ================================================================ step: squish on sand (3 variations)
steps = []
for i, s in enumerate((211, 212, 213)):
    rng = R(s)
    st = stereo(secs(0.8))
    sq = lowpass(crackle(rng, 0.35, 500, 300, 2500), 1500) * env_ad(secs(0.35), 0.02, 0.09)
    place(st, sq / np.max(np.abs(sq)), 0.0)
    th = thud(rng, 75, 0.3)
    place(st, th * np.exp(-np.arange(len(th)) / SR / 0.05) * 0.6, 0.0)
    for k in range(2):  # a couple of tiny bubbles puff up from the sand
        place(st, bubble(rng, rng.uniform(500, 900), 0.35), 0.08 + 0.09 * k, pan=rng.uniform(-0.4, 0.4))
    st = reverb(st, rng, 1.2, 0.25, lp=1500)
    st = muffle(st)
    steps.append(save(f"{OUT}/ocean_step_{'abc'[i]}.wav", norm_peak(fade(st, 0, 0.2), -8)))

# ================================================================ jump: big splash, then sinking slowly
rng = R(221)
jump = stereo(secs(4.2))
place(jump, thud(rng, 38, 2.0), 0.0)
whump = lowpass(rng.standard_normal(secs(0.8)), 900) * env_ad(secs(0.8), 0.01, 0.18)
place(jump, whump / np.max(np.abs(whump)) * 0.8, 0.0)
place(jump, bubbles(rng, 1.5, lambda t: 45 * np.exp(-t / 0.35) + 2, (250, 800)) * 0.6, 0.02)
sink = np.sin(2 * np.pi * np.cumsum(220 * (70 / 220) ** (np.arange(secs(3.0)) / secs(3.0))) / SR)
sink *= env_ad(secs(3.0), 0.3, 1.4) * 0.35
place(jump, sink, 0.4)
jump = reverb(jump, rng, 3.0, 0.35, lp=1500)
jump = muffle(jump)
jump = save(f"{OUT}/ocean_jump.wav", norm_peak(fade(jump, 0, 0.8), -3))

# ================================================================ run: swimming fast
rng = R(231)
LOOP = 4.0


def swim(rng, dur):
    """Fast swimming: a low current rumble, stroke pulses at swimming pace, bubble trails sweeping past."""
    cur = stft_noise(rng, dur, lambda u: 220 * (1 + 0.3 * np.sin(2 * np.pi * u / 2.0)), lambda u: 0.9,
                     lambda u: 0.8 + 0.2 * np.sin(2 * np.pi * u / 2.0))
    st = pan_mono(cur * 0.7, 0)
    for k in range(int(dur / 0.5) + 1):  # two strokes per second
        place(st, stroke(rng, 0.45) * 0.55, k * 0.5, pan=(-0.35, 0.35)[k % 2])
    st += bubbles(rng, dur, lambda t: 10, (300, 900), pan_fn=lambda t: 0.8 * np.sin(2 * np.pi * t / 2.0)) * 0.3
    return muffle(st)


raw = swim(rng, LOOP + 0.4)
run_loop = norm_rms(make_loop(raw, LOOP), -22)
save(f"{OUT}/ocean_run_loop.wav", run_loop)
loop_rms = np.sqrt(np.mean(run_loop ** 2))

start = stereo(secs(4.0))
cur = stft_noise(rng, 4.0, lambda u: 120 + 100 * min(u / 3, 1), lambda u: 0.9, lambda u: 0.1 + 0.9 * min(u / 3, 1) ** 1.3)
start += pan_mono(cur * 0.7, 0)
for k, tt in enumerate([0.0, 0.8, 1.45, 2.0, 2.5, 3.0, 3.5]):  # strokes speed up into swimming pace
    place(start, stroke(rng, 0.45) * (0.25 + 0.3 * min(tt / 3, 1)), tt, pan=(-0.35, 0.35)[k % 2])
start += bubbles(rng, 4.0, lambda t: 1 + 9 * min(t / 3, 1), (300, 900)) * 0.3
start = muffle(start)
start *= loop_rms / np.sqrt(np.mean(start[-secs(0.5):] ** 2))
step_peak = 10 ** (-8 / 20)
for k, (tt, g) in enumerate(zip([0, .4, .75], [1, .6, .3])):  # the last sand steps as they push off
    place(start, steps[k][:, 0] / (np.max(np.abs(steps[k])) + 1e-9) * step_peak, tt, gain=g)
start = save(f"{OUT}/ocean_run_start.wav", fade(start, 0.01, 0))

stop = stereo(secs(2.4))
cur = stft_noise(rng, 2.4, lambda u: 220 * (90 / 220) ** min(u / 2.0, 1), lambda u: 0.9, lambda u: np.exp(-u / 0.7))
stop += pan_mono(cur * 0.7, 0)
place(stop, stroke(rng, 0.6) * 0.4, 0.0)
stop += bubbles(rng, 2.4, lambda t: 8 * np.exp(-t / 0.5), (300, 900)) * 0.3
stop = muffle(stop)
stop *= loop_rms / np.sqrt(np.mean(stop[: secs(0.2)] ** 2))
stop = save(f"{OUT}/ocean_run_stop.wav", fade(stop, 0, 0.4))

# ================================================================ kick: swim kick, bubbles burst, then rise
kicks = []
for i, s in enumerate((241, 242, 243)):
    rng = R(s)
    side = (1, -1, 1)[i]
    k = stereo(secs(2.8))
    place(k, stroke(rng, 0.35), 0.0, pan=side * 0.2, gain=0.8)
    place(k, bubbles(rng, 0.6, lambda t: 55 * np.exp(-t / 0.15), (300, 1000), pan_fn=lambda t: side * min(t / 0.4, 0.9)) * 0.7, 0.03)
    # a few bubbles rising upward (each higher than the last): feet up continues from here
    for j, f0 in enumerate([420, 520, 640, 780]):
        place(k, bubble(rng, f0, 0.45, 0.18), 0.75 + 0.35 * j, pan=side * 0.3)
    k = reverb(k, rng, 2.2, 0.3, lp=1500)
    k = muffle(k)
    kicks.append(save(f"{OUT}/ocean_kick_{'abc'[i]}.wav", norm_peak(fade(k, 0, 0.4), -5)))

# ================================================================ feet up: floating to the surface
rng = R(251)
DUR = 9.0
n = secs(DUR + 1.0)
t = np.arange(n) / SR
p = np.minimum(t / DUR, 1)
build = sea_hum(rng, n, loop=False) * 0.5
build += bubbles(rng, DUR + 1.0, lambda u: 1.0 + 14 * min(u / DUR, 1) ** 2, (420, 900), rise=0.6) * 0.5
# getting clearer near the surface: the muffle ceiling opens from 1.2 kHz to 6 kHz (in steps, crossfaded)
bands = [lowpass(build[:, c], 1200, 4) for c in range(2)], [lowpass(build[:, c], 6000, 4) for c in range(2)]
mix = p ** 2
build = np.stack([bands[0][c] * (1 - mix) + bands[1][c] * mix for c in range(2)], axis=1)
place(build, whale_call(rng, 2.6, 150, 300, "up") * 0.25, 5.2, pan=0.5)
build = reverb(build, rng, 2.6, 0.3, lp=4000)
build = save(f"{OUT}/ocean_feetup_build.wav", norm_peak(fade(build, 0.2, 0.8), -7))

rng = R(252)
pay = stereo(secs(5.0))
brk = bandpass(rng.standard_normal(secs(0.6)), 300, 5000) * env_ad(secs(0.6), 0.01, 0.12)  # breaking the surface
place(pay, brk / np.max(np.abs(brk)) * 0.6, 0.0)
place(pay, whale_blow(rng), 0.6, pan=-0.4, gain=0.7)
place(pay, whale_call(rng, 2.8, 180, 380, "arc"), 1.3, pan=-0.3, gain=0.6)
waves = stft_noise(rng, 5.0, lambda u: 700, lambda u: 1.0, lambda u: 0.5 + 0.5 * np.sin(2 * np.pi * u / 3.0) ** 2)
pay += pan_mono(waves * 0.25, 0.2)
pay = reverb(pay, rng, 2.4, 0.3, lp=5000)
pay = save(f"{OUT}/ocean_feetup_payoff.wav", norm_peak(fade(pay, 0, 1.0), -4))

rng = R(253)
SW = 3.0
nsw = secs(SW)
tsw = np.arange(nsw) / SR
wave_raw = stft_noise(rng, SW + 0.4, lambda u: 400 + 400 * (1 - np.cos(2 * np.pi * 2 * u / SW)) / 2, lambda u: 0.9,
                      lambda u: 0.3 + 0.7 * (1 - np.cos(2 * np.pi * 2 * u / SW)) / 2)
bob = make_loop(pan_mono(wave_raw, 0.5 * np.sin(2 * np.pi * np.arange(len(wave_raw)) / SR / SW)), SW, 0.4)
hum_sw = sea_hum(rng, nsw, loop=True) * 0.35
swing = bob * 0.6 + hum_sw
for tt in (0.4, 1.9):  # a lap of water as each wave passes
    place(swing, bubble(rng, 380, 0.3, 0.25), tt, pan=0.5 * np.sin(2 * np.pi * tt / SW), wrap=True)
swing = reverb(swing, rng, 2.0, 0.3, lp=4000, circular=True)
swing = muffle_loop(swing, 4500)
swing = save(f"{OUT}/ocean_feetup_swing_loop.wav", norm_peak(swing, -6))

rng = R(254)
n = secs(3.0)
t = np.arange(n) / SR
sinkb = sea_hum(rng, n, loop=False) * 0.4 + bubbles(rng, 3.0, lambda u: 12 * np.exp(-u / 0.8) + 0.5, (300, 800)) * 0.4
plunge = lowpass(rng.standard_normal(secs(0.5)), 800) * env_ad(secs(0.5), 0.01, 0.12)
place(sinkb, plunge / np.max(np.abs(plunge)) * 0.6, 0.0)
mix = np.minimum(t / 1.5, 1)  # muffled again as they go back under
cl = [lowpass(sinkb[:, c], 5000, 4) for c in range(2)]
mu = [lowpass(sinkb[:, c], 1200, 4) for c in range(2)]
fstop = np.stack([cl[c] * (1 - mix) + mu[c] * mix for c in range(2)], axis=1)
fstop = reverb(fstop, rng, 2.4, 0.3, lp=2500)
fstop = save(f"{OUT}/ocean_feetup_stop.wav", norm_peak(fade(fstop, 0, 0.6), -7))

# ================================================================ pose: stillness, whale song
rng = R(261)
PL = 9.0
n = secs(PL)
song = stereo(n)
for tt, d, lo, hi, shp, pn in [(0.3, 2.6, 140, 320, "arc", -0.3), (3.2, 1.8, 260, 200, "down", 0.2),
                               (5.3, 3.0, 120, 280, "up", -0.1)]:
    place(song, whale_call(rng, d, min(lo, hi), max(lo, hi), shp), tt, pan=pn, wrap=True)
song = reverb(song, rng, 3.0, 0.45, lp=1500, circular=True)
song = muffle_loop(song, 1600)
song = save(f"{OUT}/ocean_pose_whale_loop.wav", norm_rms(song, -22))

rel = stereo(secs(3.0))
place(rel, whale_blow(rng) * 0.5, 0.0, pan=0.2)
place(rel, bubbles(rng, 1.2, lambda t: 30 * np.exp(-t / 0.3), (250, 700)) * 0.6, 0.05)
for k in range(6):  # fish dart away
    place(rel, fish_flick(rng) * 0.4, 0.6 + 0.12 * k, pan=rng.uniform(-0.9, 0.9))
rel = reverb(rel, rng, 2.4, 0.35, lp=1500)
rel = muffle(rel)
rel = save(f"{OUT}/ocean_pose_release.wav", norm_peak(fade(rel, 0, 0.5), -8))

# ================================================================ touch: fish school, then a whale duet
rng = R(271)
TL = 4.0
n = secs(TL)
school = stereo(n)
for k in range(48):  # fish circling: flicks travel around the stereo field in a loop
    tt = k * TL / 48
    place(school, fish_flick(rng) * rng.uniform(0.4, 0.9), tt, pan=0.9 * np.sin(2 * np.pi * tt / TL), wrap=True)
school += bubbles(rng, TL, lambda t: 4, (400, 900), circular=True) * 0.25
school += sea_hum(rng, n) * 0.2
school = reverb(school, rng, 2.0, 0.35, lp=1500, circular=True)
school = muffle_loop(school)
school = save(f"{OUT}/ocean_touch_school_loop.wav", norm_rms(school, -24))

rng = R(272)
duet = stereo(secs(6.5))
place(duet, whale_call(rng, 3.0, 147, 196, "up"), 0.0, pan=-0.6, gain=0.9)   # D3 -> G3
place(duet, whale_call(rng, 3.0, 196, 294, "up"), 0.7, pan=0.6, gain=0.8)    # G3 -> D4: answering a fifth up
place(duet, whale_call(rng, 2.8, 220, 294, "arc"), 3.2, pan=0.0, gain=0.6)   # together
place(duet, bubbles(rng, 1.5, lambda t: 40 * np.exp(-t / 0.4), (300, 900)) * 0.5, 0.0)
for k in range(10):
    place(duet, fish_flick(rng) * 0.35, 0.1 + 0.1 * k, pan=np.sin(k * 1.3) * 0.9)
duet = reverb(duet, rng, 3.0, 0.4, lp=1800)
duet = muffle(duet, 2200)
duet = save(f"{OUT}/ocean_touch_duet.wav", norm_peak(fade(duet, 0, 1.2), -4))

# ================================================================ previews over ambience
print("Previews")


def bed(seconds, g=1.0):
    reps = int(np.ceil(secs(seconds) / len(amb)))
    return np.tile(amb, (reps, 1))[: secs(seconds)] * g


def finish(x):
    pk = np.max(np.abs(x))
    return x * (10 ** (-2 / 20) / pk) if pk > 10 ** (-2 / 20) else x


def loopn(x, k):
    return np.tile(x, (k, 1))


pv = bed(5.0)
for k in range(6):
    place(pv, steps[k % 3], 0.5 + 0.7 * k)
save(f"{OUT}/ocean_preview_step.wav", finish(pv))

pv = bed(6.0)
place(pv, steps[0], 0.3); place(pv, jump, 1.0)
save(f"{OUT}/ocean_preview_jump.wav", finish(pv))

pv = bed(16.0)
place(pv, steps[1], 0.3); place(pv, start, 0.9); place(pv, loopn(run_loop, 2), 4.9)
place(pv, stop, 12.9); place(pv, steps[2], 15.0)
save(f"{OUT}/ocean_preview_run.wav", finish(pv))

pv = bed(9.5)
for k in range(3):
    place(pv, kicks[k], 0.4 + 3.0 * k)
save(f"{OUT}/ocean_preview_kick.wav", finish(pv))

pv = bed(24.0)
place(pv, kicks[0], 0.3)
place(pv, build, 0.3 + 1.6)  # the kick's rising bubbles hand off to the float
place(pv, pay, 10.8); place(pv, loopn(swing, 3), 12.6); place(pv, fstop, 21.4)
save(f"{OUT}/ocean_preview_kick_to_float.wav", finish(pv))

pv = bed(22.0)
place(pv, build, 0.5); place(pv, pay, 9.4); place(pv, loopn(swing, 3), 11.2); place(pv, fstop, 19.8)
save(f"{OUT}/ocean_preview_feetup.wav", finish(pv))

dur = 15.0
pv = bed(dur)
g = np.ones(secs(dur)); a, b = secs(1.0), secs(12.0)
g[a:a + secs(1.5)] = np.linspace(1, 0.3, secs(1.5)); g[a + secs(1.5):b] = 0.3
g[b:b + secs(1.0)] = np.linspace(0.3, 1, secs(1.0))
pv *= g[:, None]
wl = loopn(song, 2)[: secs(10.0)] * (np.minimum(np.linspace(0, 10, secs(10.0)) / 4.0, 1) ** 1.5)[:, None]
place(pv, fade(wl, 0, 0.6), 1.8); place(pv, rel, 12.0)
save(f"{OUT}/ocean_preview_pose.wav", finish(pv))

pv = bed(13.0)
k = secs(6.0)
sc = loopn(school, 2)[:k] * (0.1 + 0.9 * np.linspace(0, 1, k) ** 1.3)[:, None]
place(pv, fade(sc, 0, 0.5), 0.3); place(pv, duet, 6.0)
save(f"{OUT}/ocean_preview_touch.wav", finish(pv))

# ================================================================ full scene demo
print("Scene demo")
scene = bed(90.0)
cur = 0.8
for k in range(4):
    place(scene, steps[k % 3], cur); cur += 0.7
place(scene, jump, cur); cur += 3.0
place(scene, start, cur); cur += 4.0
place(scene, run_loop, cur); cur += 4.0
place(scene, stop, cur); cur += 2.2
place(scene, steps[0], cur); cur += 1.2
place(scene, kicks[1], cur); cur += 1.6
place(scene, build, cur); cur += 8.9
place(scene, pay, cur); cur += 1.8
place(scene, loopn(swing, 2), cur); cur += 6.0
place(scene, fstop, cur); cur += 2.8
gs = np.ones(len(scene)); a = secs(cur)
gs[a:a + secs(1.5)] = np.linspace(1, 0.3, secs(1.5)); gs[a + secs(1.5):a + secs(10.0)] = 0.3
gs[a + secs(10.0):a + secs(11.0)] = np.linspace(0.3, 1, secs(1.0))
scene += bed(90.0) * (gs - 1)[:, None]
wl = loopn(song, 2)[: secs(8.5)] * (np.minimum(np.linspace(0, 8.5, secs(8.5)) / 3.5, 1) ** 1.5)[:, None]
place(scene, fade(wl, 0, 0.6), cur + 1.0); place(scene, rel, cur + 10.0); cur += 12.5
k = secs(5.0)
sc = loopn(school, 2)[:k] * (0.1 + 0.9 * np.linspace(0, 1, k) ** 1.3)[:, None]
place(scene, fade(sc, 0, 0.5), cur); cur += 4.8
place(scene, duet, cur); cur += 6.5
scene = scene[: secs(cur + 1.0)]
save(f"{OUT}/ocean_scene_demo.wav", finish(fade(scene, 0.8, 1.2)))
print(f"scene length {cur + 1.0:.1f} s")

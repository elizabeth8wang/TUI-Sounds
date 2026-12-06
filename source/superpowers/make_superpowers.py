"""Tui Option 2, Superpowers theme (generic, no branded characters): every sound, previews, scene demo.

Transitions are designed in:
  * Ambience: a low power hum and high rooftop wind, always on. Charging (pose) dips the wind and lets the
    charge take over; release brings it back.
  * Jump = power landing: boom + zap + a shockwave that whooshes outward. That shockwave is the same whoosh
    that opens super-speed, so jump flows into run.
  * Run: energized steps speed up and blur into a streaking whoosh; stopping = a skid and power-down, then steps.
  * Kick = power blast: a quick zap then a blast whoosh. Its tail is a rising 'lift' tone. If the feet keep
    rising, feet up starts with that same lift tone, so the blast launches you into flight.
  * Feet up = flying: hover hum rises with energy sparkles (few -> many), payoff = take-off whoom,
    swinging feet = soaring past clouds (slow 3 s swing), feet down = landing (pitch falls) then a step.
  * Pose = charging up: a tone climbs and crackles the longer they hold; release = power burst.
  * Touch = team-up: each kid has a power hum, out of tune when apart; as feet get closer they slide
    into tune (the wobble slows); contact = a big team-up chord.
"""
import sys
import numpy as np

sys.path.insert(0, "../jungle")
from jungle_lib import *  # noqa: E402,F401

OUT = "."
R = lambda seed: np.random.default_rng(seed)
PENTA = [0, 2, 4, 7, 9]
HIGH = [84 + o * 12 + p for o in range(2) for p in PENTA]


def midi_hz(m):
    return 440 * 2 ** ((m - 69) / 12)


# ------------------------------------------------------------------ extra synth pieces
def bell(freq, dur=1.2, amp=1.0):
    t = np.arange(secs(dur)) / SR
    x = np.zeros_like(t)
    for ratio, a, dec in [(1.0, 1.0, 1.6), (2.76, 0.35, 3.5), (5.40, 0.15, 6.0)]:
        if freq * ratio < SR / 2 - 1000:
            x += a * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-dec * t)
    return x * np.minimum(t / 0.002, 1) * amp


def glide(f_start, f_end, dur, shape="exp", harmonics=(1.0, 0.35, 0.15), vib=0.0):
    """A tone that slides in pitch: risers, power-downs, charge-ups."""
    n = secs(dur)
    t = np.arange(n) / SR
    p = t / dur
    f = f_start * (f_end / f_start) ** p if shape == "exp" else f_start + (f_end - f_start) * p
    if vib:
        f = f * (1 + vib * np.sin(2 * np.pi * 6 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(a * np.sin((k + 1) * ph) for k, a in enumerate(harmonics))
    return x / np.max(np.abs(x))


def zap(rng, f0=1800, dur=0.22):
    """Electric zap: buzzy tone diving in pitch + crackle."""
    n = secs(dur)
    t = np.arange(n) / SR
    f = f0 * np.exp(-t / (dur / 2.5)) + 120
    ph = np.cumsum(f) / SR
    saw = 2 * (ph % 1) - 1
    x = saw * env_ad(n, 0.002, dur / 2.5)
    x += 0.6 * crackle(rng, dur, 1800, 2500, 10000) * env_ad(n, 0.001, dur / 3)
    x = highpass(x, 150)
    return x / np.max(np.abs(x))


def stft_noise(rng, dur, fc_fn, bw_fn, lvl_fn, hop=256):
    """Noise whose band (fc, octave width) and level follow functions of time: whooshes, streaks, wind."""
    N = 2048
    freqs = np.fft.rfftfreq(N, 1 / SR)
    win = np.hanning(N)
    nf = int(dur * SR / hop) + 1
    out = np.zeros((nf - 1) * hop + N)
    for i in range(nf):
        t = i * hop / SR
        fc, bw, lv = fc_fn(t), bw_fn(t), lvl_fn(t)
        mag = np.exp(-0.5 * (np.log2(np.maximum(freqs, 20) / fc) / bw) ** 2)
        mag[freqs < 50] = 0
        fr = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(freqs))), N) * win
        out[i * hop: i * hop + N] += fr * lv
    out = out[N // 2: N // 2 + secs(dur)]
    return out / (np.max(np.abs(out)) + 1e-12)


def make_loop(raw_st, loop_s, xf_s=0.3):
    n, X = secs(loop_s), secs(xf_s)
    y = raw_st[:n].copy()
    fi = np.sqrt(np.linspace(0, 1, X))[:, None]
    y[:X] = raw_st[:X] * fi + raw_st[n:n + X] * np.sqrt(1 - fi ** 2)
    return y


def power_hum(n, f0, detune=0.0, loop_s=None):
    """Steady electric hum: a few harmonics, slight shimmer. Snapped to the loop length when given."""
    t = np.arange(n) / SR
    snap = (lambda f: round(f * loop_s) / loop_s) if loop_s else (lambda f: f)
    x = np.zeros(n)
    for k, a in enumerate([1.0, 0.5, 0.25, 0.12]):
        x += a * np.sin(2 * np.pi * snap((f0 + detune) * (k + 1)) * t)
    shimmer = 0.85 + 0.15 * np.sin(2 * np.pi * snap(3.0) * t)
    return x * shimmer / 1.9


print("Superpowers sounds")
# ================================================================ ambience (10 s loop)
rng = R(101)
L = 10.0
n = secs(L)
t = np.arange(n) / SR
hum = power_hum(n, 55, loop_s=L) * 0.75 + power_hum(n, 110.5, loop_s=L) * 0.3  # slow beating = 'alive' power
wind = circ_noise(n, rng, 300, 3000, tilt=-1.0)
wind *= 0.6 + 0.4 * np.sin(2 * np.pi * (round(0.15 * L) / L) * t + 1)
amb = pan_mono(hum, 0) + pan_mono(wind * 0.25, -0.2) + pan_mono(np.roll(wind, n // 2) * 0.2, 0.4)
for tt in (2.2, 6.9):  # a far-off hero zooming past
    pas = stft_noise(rng, 1.6, lambda s: 600 * (2400 / 600) ** np.sin(np.pi * s / 1.6), lambda s: 0.6,
                     lambda s: np.sin(np.pi * s / 1.6) ** 2)
    place(amb, pan_mono(pas, np.linspace(-0.8, 0.8, len(pas))) * 0.18, tt, wrap=True)
amb = reverb(amb, rng, 1.8, 0.3, circular=True)
amb = save(f"{OUT}/power_ambience_loop.wav", norm_rms(amb, -29))

# ================================================================ step: energized footsteps (3 variations)
steps = []
for i, s in enumerate((111, 112, 113)):
    rng = R(s)
    st = stereo(secs(0.7))
    th = thud(rng, 70, 0.3)
    place(st, th * np.exp(-np.arange(len(th)) / SR / 0.06) * 0.7, 0.0)  # short, tight footfall
    note = [69, 72, 74][i]  # A4 / C5 / D5: little energy 'zips' that sound good together
    zp = glide(midi_hz(note), midi_hz(note + 7), 0.12, harmonics=(1.0, 0.3)) * env_ad(secs(0.12), 0.003, 0.05)
    place(st, zp * 0.3, 0.01, pan=(-0.2, 0.0, 0.2)[i])
    place(st, crackle(rng, 0.15, 400, 3000, 9000) * 0.25, 0.0)
    st = reverb(st, rng, 0.8, 0.2)
    steps.append(save(f"{OUT}/power_step_{'abc'[i]}.wav", norm_peak(fade(st, 0, 0.15), -8)))

# ================================================================ jump: power landing + shockwave
rng = R(121)
jump = stereo(secs(3.2))
place(jump, thud(rng, 40, 1.8), 0.0)
place(jump, zap(rng, 2200, 0.35) * 0.55, 0.0)
shock = stft_noise(rng, 1.6, lambda s: 300 * (2200 / 300) ** min(s / 0.5, 1) * (1 - 0.3 * max(s - 0.5, 0)),
                   lambda s: 0.7, lambda s: np.exp(-s / 0.45) * min(s / 0.03, 1))
spread = np.linspace(0, 1, len(shock))
jump[: len(shock), 0] += shock * 0.45 * (1 + spread) / 2
jump[: len(shock), 1] += shock * 0.45 * (1 + spread) / 2
place(jump, thud(rng, 30, 2.2) * 0.6, 0.02)                     # sub-bass ground shake
place(jump, crackle(rng, 0.8, 900, 400, 5000) * env_ad(secs(0.8), 0.005, 0.25)[:] * 0.35, 0.02)  # debris
jump = reverb(jump, rng, 1.8, 0.3)
jump = save(f"{OUT}/power_jump.wav", norm_peak(fade(jump, 0, 0.6), -3))

# ================================================================ run: super-speed start / loop / stop
rng = R(131)
LOOP = 4.0


def streak(rng, dur):
    """Super-speed, no whoosh: a loud speed hum that throbs with the running pace, a high whine, crackling sparks."""
    n = secs(dur)
    tt = np.arange(n) / SR
    f = 220 * (1 + 0.03 * np.sin(2 * np.pi * 1.0 * tt))           # slight pitch sway as they weave
    ph = 2 * np.pi * np.cumsum(f) / SR
    hum = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph) + 0.12 * np.sin(4 * ph)
    hum *= 0.6 + 0.4 * np.cos(2 * np.pi * 8.0 * tt)                 # throbs at running pace
    sub = np.sin(ph / 2) * 0.35
    whine = np.sin(2 * np.pi * 1320 * tt + 3 * np.sin(2 * np.pi * 1.0 * tt)) * 0.08
    sparks = crackle(rng, dur, 300, 2500, 8000)
    sparks = sparks / (np.max(np.abs(sparks)) + 1e-12) * 0.25
    x = (hum + sub) / 2.2 + whine + sparks
    return pan_mono(x, 0.4 * np.sin(2 * np.pi * tt / dur))


raw = streak(rng, LOOP + 0.3)
run_loop = norm_rms(make_loop(raw, LOOP), -22)
save(f"{OUT}/power_run_loop.wav", run_loop)
loop_rms = np.sqrt(np.mean(run_loop ** 2))

n4 = secs(4.0)
t4 = np.arange(n4) / SR
p4 = np.minimum(t4 / 3.0, 1)
f4 = 110 * 2 ** p4                                               # spins up an octave to running pitch
ph4 = 2 * np.pi * np.cumsum(f4) / SR
hum4 = (np.sin(ph4) + 0.5 * np.sin(2 * ph4) + 0.25 * np.sin(3 * ph4)) * (0.6 + 0.4 * np.cos(2 * np.pi * np.cumsum(2 + 6 * p4) / SR))
start = pan_mono((hum4 + 0.35 * np.sin(ph4 / 2)) / 2.2 * (0.15 + 0.85 * p4 ** 1.2), 0)
start *= loop_rms / np.sqrt(np.mean(start[-secs(0.5):] ** 2))
step_peak = 10 ** (-8 / 20)
for k, (tt, g) in enumerate(zip([0, .25, .45, .62, .76, .88, .98], [1, .85, .7, .55, .4, .25, .12])):
    place(start, steps[k % 3][:, 0] / (np.max(np.abs(steps[k % 3])) + 1e-9) * step_peak, tt,
          pan=(-0.2, 0.2)[k % 2], gain=g)
start = save(f"{OUT}/power_run_start.wav", fade(start, 0.003, 0))

n5 = secs(1.8)
t5 = np.arange(n5) / SR
f5 = 220 * (55 / 220) ** np.minimum(t5 / 1.2, 1)                # winds down two octaves
ph5 = 2 * np.pi * np.cumsum(f5) / SR
stop = pan_mono((np.sin(ph5) + 0.5 * np.sin(2 * ph5) + 0.25 * np.sin(3 * ph5)) / 1.75 * np.exp(-t5 / 0.6), 0)
place(stop, thud(rng, 60, 0.8) * 0.5, 0.05)                      # planting the feet
stop *= loop_rms / np.sqrt(np.mean(stop[: secs(0.2)] ** 2))
stop = save(f"{OUT}/power_run_stop.wav", fade(stop, 0, 0.3))

# ================================================================ kick: power blast, tail = lift tone
LIFT_START = 330.0  # Hz: the kick's lift tone ends where the flying hover starts
kicks = []
for i, s in enumerate((141, 142, 143)):
    rng = R(s)
    side = (1, -1, 1)[i]
    k = stereo(secs(2.6))
    place(k, zap(rng, 1400 + 200 * i, 0.12) * 0.5, 0.0, pan=side * 0.1)
    blast = stft_noise(rng, 0.9, lambda u: 500 * (3000 / 500) ** min(u / 0.15, 1), lambda u: 0.8,
                       lambda u: min(u / 0.02, 1) * np.exp(-max(u - 0.05, 0) / 0.18))
    place(k, pan_mono(blast, np.linspace(0, side * 0.9, len(blast))) * 0.9, 0.06)
    place(k, thud(rng, 55, 0.9) * 0.9, 0.06)
    place(k, zap(rng, 900, 0.18) * 0.35, 0.07, pan=side * 0.4)  # crack of the hit
    # rising lift tone: if feet keep rising, the flying sound continues from here
    lft = glide(110, LIFT_START, 1.6, harmonics=(1.0, 0.4, 0.2)) * np.linspace(0, 1, secs(1.6)) ** 1.5
    lft *= np.concatenate([np.ones(secs(1.3)), np.linspace(1, 0, secs(0.3))])
    place(k, lft * 0.2, 0.8)
    k = reverb(k, rng, 1.2, 0.25)
    kicks.append(save(f"{OUT}/power_kick_{'abc'[i]}.wav", norm_peak(fade(k, 0, 0.3), -5)))

# ================================================================ feet up: flying
rng = R(151)
DUR = 9.0
n = secs(DUR + 1.0)
t = np.arange(n) / SR
p = np.minimum(t / DUR, 1)
f_hover = LIFT_START * (660 / LIFT_START) ** (p ** 1.5)    # hover hum climbs as they rise
ph = 2 * np.pi * np.cumsum(f_hover) / SR
hover = (np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)) * (0.12 + 0.5 * p ** 1.2)
air = stft_noise(rng, DUR + 1.0, lambda u: 500 + 900 * min(u / DUR, 1), lambda u: 0.7,
                 lambda u: 0.05 + 0.5 * min(u / DUR, 1) ** 2)
# energy pulses in the hum speed up as they rise: slow throb (few) -> faster -> fast flutter (many)
rate = 1.5 + 10.5 * p ** 2
pulse = 0.65 + 0.35 * np.cos(2 * np.pi * np.cumsum(rate) / SR)
sub = np.sin(ph / 2) * (0.1 + 0.4 * p)  # an octave below for weight
build = pan_mono((hover * pulse + sub) * 0.9 + air * 0.45, 0)
build = reverb(build, rng, 1.8, 0.3)
build = save(f"{OUT}/power_feetup_build.wav", norm_peak(fade(build, 0.05, 0.8), -7))

rng = R(152)
pay = stereo(secs(4.0))
whoom = stft_noise(rng, 2.0, lambda u: 250 * (2500 / 250) ** min(u / 0.6, 1), lambda u: 0.8,
                   lambda u: min(u / 0.08, 1) * np.exp(-max(u - 0.4, 0) / 0.5))
place(pay, pan_mono(whoom, np.linspace(-0.5, 0.5, len(whoom))) * 0.7, 0.0)
place(pay, thud(rng, 42, 1.6) * 0.8, 0.0)
place(pay, zap(rng, 1200, 0.25) * 0.3, 0.0)
hv = glide(660, 660, 4.0, harmonics=(1.0, 0.35, 0.15)) * np.minimum(np.arange(secs(4.0)) / secs(0.5), 1) * 0.35
hv += glide(330, 330, 4.0, harmonics=(1.0, 0.3)) * np.minimum(np.arange(secs(4.0)) / secs(0.5), 1) * 0.25
place(pay, hv, 0.0)
pay = reverb(pay, rng, 2.2, 0.35)
pay = save(f"{OUT}/power_feetup_payoff.wav", norm_peak(fade(pay, 0, 0.8), -4))

rng = R(153)
SW = 3.0
n = secs(SW)
t = np.arange(n) / SR
soar_raw = stft_noise(rng, SW + 0.35, lambda u: 450 * (1200 / 450) ** ((1 - np.cos(2 * np.pi * 2 * u / SW)) / 2),
                      lambda u: 0.7, lambda u: 0.22 + 0.78 * (1 - np.cos(2 * np.pi * 2 * u / SW)) / 2)
soar = make_loop(pan_mono(soar_raw, 0.6 * np.sin(2 * np.pi * np.arange(len(soar_raw)) / SR / SW)), SW, 0.3)
hov = power_hum(n, round(660 * SW) / SW / 2, loop_s=SW) * 0.55  # steady hover underneath (330 Hz family)
swing = soar * 0.6 + pan_mono(hov, 0)
swing = reverb(swing, rng, 1.6, 0.3, circular=True)
swing = save(f"{OUT}/power_feetup_swing_loop.wav", norm_peak(swing, -6))

rng = R(154)
land = stereo(secs(2.4))
place(land, glide(330, 110, 1.6, harmonics=(1.0, 0.35, 0.15)) * env_ad(secs(1.6), 0.02, 0.9) * 0.5, 0.0)
place(land, stft_noise(rng, 1.4, lambda u: 1200 * (300 / 1200) ** (u / 1.4), lambda u: 0.7,
                       lambda u: 1 - u / 1.4) * 0.5, 0.0)
place(land, thud(rng, 60, 0.6) * 0.5, 1.5)
land = reverb(land, rng, 1.4, 0.3)
land = save(f"{OUT}/power_feetup_stop.wav", norm_peak(fade(land, 0, 0.3), -6))

# ================================================================ pose: charging up
rng = R(161)
CH = 8.0
n = secs(CH)
t = np.arange(n) / SR
p = t / CH
fch = 110 * (880 / 110) ** (p ** 1.2)
ph = 2 * np.pi * np.cumsum(fch) / SR
charge = (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph + 0.3 * np.sin(2 * np.pi * 7 * t)))
charge *= 0.15 + 0.85 * p
crk = lowpass(crackle(rng, CH, 950, 2000, 7000), 6000) * (p ** 3)
charge_st = pan_mono(charge * 0.6 + crk * 0.3, 0) + pan_mono(lowpass(crackle(rng, CH, 600, 2500, 7000), 6000) * p ** 3.5 * 0.18, 0.5)
charge_st = reverb(charge_st, rng, 1.2, 0.25)
charge_st = save(f"{OUT}/power_pose_charge.wav", norm_peak(fade(charge_st, 0.3, 0.05), -7))

FL = 2.0  # fully charged: a shimmering hold at the top pitch (seamless)
n = secs(FL)
t = np.arange(n) / SR
fullc = power_hum(n, round(440 * FL) / FL, loop_s=FL) * 0.5 + power_hum(n, round(441.5 * FL) / FL, loop_s=FL) * 0.3
fullc_st = pan_mono(fullc, 0) + pan_mono(circ_noise(n, rng, 3000, 9000) * 0.06, 0.4)
fullc_st = save(f"{OUT}/power_pose_full_loop.wav", norm_rms(fullc_st, -19))

rng = R(162)
rel = stereo(secs(3.0))
burst = stft_noise(rng, 1.5, lambda u: 2500 * (400 / 2500) ** min(u / 1.2, 1), lambda u: 0.9,
                   lambda u: min(u / 0.01, 1) * np.exp(-u / 0.35))
place(rel, pan_mono(burst, 0) * 0.8, 0.0)
place(rel, thud(rng, 45, 1.4) * 0.8, 0.0)
place(rel, zap(rng, 1600, 0.3) * 0.4, 0.0)
stab = power_hum(secs(1.5), 110) * env_ad(secs(1.5), 0.005, 0.5)
place(rel, stab * 0.5, 0.0)
rel = reverb(rel, rng, 2.0, 0.35)
rel = save(f"{OUT}/power_pose_release.wav", norm_peak(fade(rel, 0, 0.6), -4))

# ================================================================ touch: team-up
rng = R(171)
TL = 4.0
n = secs(TL)
t = np.arange(n) / SR
# two powers: Kid A low (C3), Kid B a fifth up (G3). 'Apart' = detuned (fast wobble); 'close' = in tune.
snapL = lambda f: round(f * TL) / TL
far = np.stack([power_hum(n, snapL(130.8), loop_s=TL), power_hum(n, snapL(196.0 * 1.035), loop_s=TL)], axis=1)
near = np.stack([power_hum(n, snapL(130.8), loop_s=TL), power_hum(n, snapL(196.0), loop_s=TL)], axis=1)
far = save(f"{OUT}/power_touch_apart_loop.wav", norm_rms(far, -22))
near = save(f"{OUT}/power_touch_close_loop.wav", norm_rms(near, -20))

rng = R(172)
team = stereo(secs(5.5))
tt = np.arange(secs(5.5)) / SR
envc = (1 - np.exp(-tt / 0.25)) * np.exp(-np.maximum(tt - 1.2, 0) / 1.5)
for i, m in enumerate([48, 55, 60, 64, 67, 72]):  # C major, wide and bright
    f = midi_hz(m)
    for c, d in enumerate((-0.5, 0.5)):
        team[:, c] += envc * (np.sin(2 * np.pi * (f + d) * tt) + 0.3 * np.sin(2 * np.pi * 2 * (f + d) * tt)) / (1 + 0.3 * i)
place(team, thud(rng, 40, 2.0) * 0.9, 0.0)
place(team, zap(rng, 1800, 0.35) * 0.35, 0.0)
team = reverb(team, rng, 2.4, 0.35)
team = save(f"{OUT}/power_touch_teamup.wav", norm_peak(fade(team, 0, 1.0), -4))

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
save(f"{OUT}/power_preview_step.wav", finish(pv))

pv = bed(5.0)
place(pv, steps[0], 0.3); place(pv, jump, 1.0)
save(f"{OUT}/power_preview_jump.wav", finish(pv))

pv = bed(16.0)
place(pv, steps[1], 0.3); place(pv, start, 0.9); place(pv, loopn(run_loop, 2), 4.9)
place(pv, stop, 12.9); place(pv, steps[2], 15.0)
save(f"{OUT}/power_preview_run.wav", finish(pv))

pv = bed(9.0)
for k in range(3):
    place(pv, kicks[k], 0.4 + 2.8 * k)
save(f"{OUT}/power_preview_kick.wav", finish(pv))

pv = bed(23.0)
place(pv, kicks[0], 0.3)
place(pv, build, 0.3 + 2.3)  # lift tone hands off to the hover hum
place(pv, pay, 11.4); place(pv, loopn(swing, 3), 12.8); place(pv, land, 21.8 - 1.2)
save(f"{OUT}/power_preview_kick_to_flight.wav", finish(pv))

pv = bed(21.0)
place(pv, build, 0.5); place(pv, pay, 9.4); place(pv, loopn(swing, 3), 10.8); place(pv, land, 18.6)
save(f"{OUT}/power_preview_feetup.wav", finish(pv))

dur = 14.0
pv = bed(dur)
g = np.ones(secs(dur)); a, b = secs(1.0), secs(11.0)
g[a:a + secs(1.0)] = np.linspace(1, 0.35, secs(1.0)); g[a + secs(1.0):b] = 0.35
g[b:b + secs(1.0)] = np.linspace(0.35, 1, secs(1.0))
pv *= g[:, None]
place(pv, charge_st, 1.0); place(pv, loopn(fullc_st, 1), 9.0); place(pv, rel, 11.0)
save(f"{OUT}/power_preview_pose.wav", finish(pv))

pv = bed(12.0)
k = secs(6.0)
mixw = np.linspace(0, 1, k) ** 1.2
gl = loopn(far, 2)[:k] * (1 - mixw)[:, None] + loopn(near, 2)[:k] * mixw[:, None]  # sliding into tune
gl *= (0.15 + 0.85 * np.linspace(0, 1, k) ** 1.2)[:, None]
place(pv, fade(gl, 0, 0.4), 0.3); place(pv, team, 6.0)
save(f"{OUT}/power_preview_touch.wav", finish(pv))

# ================================================================ full scene demo
print("Scene demo")
scene = bed(80.0)
cur = 0.6
for k in range(4):
    place(scene, steps[k % 3], cur); cur += 0.65
place(scene, jump, cur); cur += 1.6
place(scene, start, cur); cur += 4.0
place(scene, run_loop, cur); cur += 4.0
place(scene, stop, cur); cur += 2.0
place(scene, steps[0], cur); cur += 1.2
place(scene, kicks[1], cur); cur += 2.3
place(scene, build, cur); cur += 8.9
place(scene, pay, cur); cur += 1.4
place(scene, loopn(swing, 2), cur); cur += 6.0
place(scene, land, cur); cur += 2.6
gs = np.ones(len(scene)); a = secs(cur)
gs[a:a + secs(1.0)] = np.linspace(1, 0.35, secs(1.0)); gs[a + secs(1.0):a + secs(10.0)] = 0.35
gs[a + secs(10.0):a + secs(11.0)] = np.linspace(0.35, 1, secs(1.0))
scene += bed(80.0) * (gs - 1)[:, None]
place(scene, charge_st, cur); place(scene, fullc_st, cur + 8.0); place(scene, rel, cur + 10.0); cur += 12.5
k = secs(5.0)
mixw = np.linspace(0, 1, k) ** 1.2
gl = loopn(far, 2)[:k] * (1 - mixw)[:, None] + loopn(near, 2)[:k] * mixw[:, None]
gl *= (0.15 + 0.85 * np.linspace(0, 1, k) ** 1.2)[:, None]
place(scene, fade(gl, 0, 0.4), cur); cur += 4.8
place(scene, team, cur); cur += 5.5
scene = scene[: secs(cur + 1.0)]
save(f"{OUT}/power_scene_demo.wav", finish(fade(scene, 0.5, 1.0)))
print(f"scene length {cur + 1.0:.1f} s")

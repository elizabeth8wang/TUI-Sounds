"""Tui Option 2, Jungle theme: every sound plus previews and a full transition demo.

Transitions are designed in:
  * Ambience is always on underneath (insects, distant birds). Pose dips it; release brings it back.
  * Jump (elephant stomp) startles birds into flight -> the same wing flaps open the run.
  * Run: leaf crunches fade into rushing through foliage; stopping settles back into leaf steps.
  * Kick = river splash whose droplets keep falling. If the feet keep rising, feet-up starts with
    the very same drops, so the splash turns into rain from the canopy.
  * Feet up: rain builds (few drops -> many) and monkeys gather above; payoff = canopy shower + monkey troupe;
    swinging feet = vine swooshes with monkey whoops in the rain; feet down = rain eases to drips.
  * Pose: the jungle hushes and a big cat purrs nearby; moving again = a huff and the birds come back.
  * Touch: animals gather (chorus thickens as feet approach); contact = every animal calls together.
"""
import numpy as np
from jungle_lib import *

OUT = "."
R = lambda seed: np.random.default_rng(seed)


def smooth_whoosh(rng, dur, period, lo=450, hi=1200, floor=0.22, loop=True):
    """Smooth vine-swing whoosh: one swoosh per half period, band rises with each pass."""
    N_FFT, HOP = 2048, 256
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    win = np.hanning(N_FFT)
    total = dur + (0.3 if loop else 0)
    nf = int(total * SR / HOP) + 1
    out = np.zeros((nf - 1) * HOP + N_FFT)
    for i in range(nf):
        t = i * HOP / SR
        sw = (1 - np.cos(2 * np.pi * 2 * t / period)) / 2
        fc = lo * (hi / lo) ** sw
        mag = np.exp(-0.5 * (np.log2(np.maximum(freqs, 20) / fc) / (0.65 + 0.15 * sw)) ** 2)
        mag[freqs < 60] = 0
        fr = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(freqs))), N_FFT) * win
        out[i * HOP: i * HOP + N_FFT] += fr * (floor + (1 - floor) * sw)
    out = out[N_FFT // 2:]
    n = secs(dur)
    if loop:
        X = secs(0.25)
        y = out[:n].copy()
        fi = np.sqrt(np.linspace(0, 1, X))
        y[:X] = out[:X] * fi + out[n:n + X] * np.sqrt(1 - fi ** 2)
    else:
        y = out[:n]
    t = np.arange(n) / SR
    return pan_mono(y / np.max(np.abs(y)), 0.6 * np.sin(2 * np.pi * t / period))


print("Jungle sounds")
# ============================================================ ambience (10 s loop)
rng = R(1)
L = 10.0
n = secs(L)
amb = insects(rng, n, loop=True)
rust = circ_noise(n, rng, 800, 6000, tilt=-0.8)
amb += pan_mono(rust * 0.05, -0.2)
for tt, kind in [(0.8, "whistle"), (3.1, "trill"), (5.6, "up"), (6.0, "up"), (8.4, "whistle")]:
    place(amb, chirp(rng, kind), tt, pan=rng.uniform(-0.8, 0.8), gain=rng.uniform(0.25, 0.4), wrap=True)
amb = reverb(amb, rng, 1.6, 0.35, circular=True)
amb = norm_rms(amb, -32)
save(f"{OUT}/jungle_ambience_loop.wav", amb)

# ============================================================ step (3 variations)
steps = []
for i, s in enumerate((11, 12, 13)):
    rng = R(s)
    st = pan_mono(leaf_step(rng), 0)
    st = reverb(np.vstack([st, stereo(secs(0.25))]), rng, 0.6, 0.15)
    steps.append(save(f"{OUT}/jungle_step_{'abc'[i]}.wav", norm_peak(fade(st, 0, 0.1), -8)))

# ============================================================ jump: big natural stomp, birds startle
rng = R(21)
jump = stereo(secs(3.6))
place(jump, big_step(rng, 1.0), 0.0, gain=1.0)           # a giant, natural footstep
place(jump, leaves_shake(rng, 1.6), 0.05, pan=0.0, gain=0.3)
place(jump, wing_flaps(rng, 10, 12, -0.2, -0.9), 0.35, gain=0.35)
place(jump, wing_flaps(rng, 9, 10, 0.2, 0.9), 0.45, gain=0.3)
place(jump, chirp(rng, "alarm", 3600), 0.5, pan=-0.6, gain=0.3)
place(jump, chirp(rng, "alarm", 4200), 0.75, pan=0.7, gain=0.25)
jump = reverb(jump, rng, 1.8, 0.3)
jump = save(f"{OUT}/jungle_jump.wav", norm_peak(fade(jump, 0, 0.6), -3))

# ============================================================ run: start / loop / stop
rng = R(31)
LOOP = 4.0


def foliage(rng, dur, loop):
    n = secs(dur)
    swish = circ_noise(n, rng, 700, 5000, tilt=-0.5) if loop else bandpass(rng.standard_normal(n), 700, 5000)
    cr = crackle(rng, dur, 700, 1500, 8500)
    if loop:  # make the crackle seamless by wrapping its tail
        cr = cr + np.roll(cr, n // 2) * 0  # crackle grains are tiny; edges handled by crossfade below
    t = np.arange(n) / SR
    sway = 0.75 + 0.25 * np.sin(2 * np.pi * (round(1.0 * dur) / dur) * t)
    x = (0.55 * swish / np.max(np.abs(swish)) + 0.6 * cr / np.max(np.abs(cr))) * sway
    return pan_mono(x, 0.5 * np.sin(2 * np.pi * t / dur))


# loop (seamless with crossfade)
raw = foliage(rng, LOOP + 0.3, loop=False)
place(raw, chirp(rng, "alarm", 3900), 1.1, pan=0.7, gain=0.18)
place(raw, chirp(rng, "trill"), 2.9, pan=-0.7, gain=0.15)
nL, X = secs(LOOP), secs(0.3)
run_loop = raw[:nL].copy()
fi = np.sqrt(np.linspace(0, 1, X))[:, None]
run_loop[:X] = raw[:X] * fi + raw[nL:nL + X] * np.sqrt(1 - fi ** 2)
run_loop = norm_rms(run_loop, -22)
save(f"{OUT}/jungle_run_loop.wav", run_loop)
loop_rms = np.sqrt(np.mean(run_loop ** 2))

# start: crunches at running pace fade out while foliage rush rises; birds flush
start = stereo(secs(4.0))
fol = foliage(rng, 4.0, loop=False)
rise = np.linspace(0, 1, len(fol)) ** 1.3
start += fol * rise[:, None]
place(start, wing_flaps(rng, 12, 13, 0, 0.9), 0.9, gain=0.5)
start *= loop_rms / np.sqrt(np.mean(start[-secs(0.5):] ** 2))
# crunches at the same loudness as a normal step (peak -8 dBFS), fading out over 1.5 s
step_peak = 10 ** (-8 / 20)
for k, (tt, g) in enumerate(zip([0, .28, .56, .84, 1.12, 1.4], [1, .8, .6, .42, .26, .12])):
    place(start, leaf_step(R(300 + k)) * step_peak, tt, pan=(-0.2, 0.2)[k % 2], gain=g)
start = save(f"{OUT}/jungle_run_start.wav", fade(start, 0.003, 0))

# stop: rush falls away, leaves settle
stop = foliage(rng, 1.6, loop=False) * (np.linspace(1, 0, secs(1.6)) ** 2)[:, None]
place(stop, crackle(rng, 0.6, 200, 2000, 8000) * 0.5, 0.7, pan=0.2)
stop *= loop_rms / np.sqrt(np.mean(stop[: secs(0.2)] ** 2))
stop = save(f"{OUT}/jungle_run_stop.wav", fade(stop, 0, 0.3))

# ============================================================ kick: kick a tree, water showers off the leaves
kicks = []
for i, s_ in enumerate((41, 42, 43)):
    rng = R(s_)
    k = stereo(secs(3.0))
    side = (1, -1, 1)[i]
    place(k, wood_knock(rng, (165, 185, 150)[i]), 0.0, pan=side * 0.2)
    place(k, leaves_shake(rng, 1.6), 0.03, pan=side * 0.3, gain=0.4)
    shower = rain(rng, 2.6, lambda t: 0.9 * np.exp(-max(t - 0.15, 0) / 0.6) * min(t / 0.12, 1))
    place(k, shower * 0.5, 0.12)
    k = reverb(k, rng, 1.2, 0.25)
    kicks.append(save(f"{OUT}/jungle_kick_{'abc'[i]}.wav", norm_peak(fade(k, 0, 0.4), -5)))

# ============================================================ feet up: rain + monkeys
rng = R(51)
DUR = 9.0
build = rain(rng, DUR + 1.0, lambda t: 0.08 + 0.92 * (min(t, DUR) / DUR) ** 1.8) * 0.8  # drizzle -> downpour
# monkeys gather above: one distant hoot, then a couple, then several (higher in the canopy = higher pitch)
for tt, kind, g in [(3.8, "hoo", 0.15), (5.6, "hoo", 0.22), (6.8, "aah", 0.2), (7.6, "hoo", 0.3), (8.3, "aah", 0.3)]:
    place(build, monkey_call(rng, kind), tt, pan=rng.uniform(-0.8, 0.8), gain=g)
build = reverb(build, rng, 1.8, 0.35)
build = save(f"{OUT}/jungle_feetup_build.wav", norm_peak(fade(build, 0, 0.8), -7))

rng = R(52)
pay = rain(rng, 4.5, lambda t: 0.75 + 0.25 * np.exp(-t / 1.5)) * 0.8  # canopy shower
for tt, kind, pn in [(0.15, "aah", -0.5), (0.35, "hoo", 0.6), (0.6, "aah", 0.2), (0.9, "hoo", -0.7), (1.3, "aah", 0.7)]:
    place(pay, monkey_call(rng, kind), tt, pan=pn, gain=0.55)
place(pay, leaves_shake(rng, 1.5), 0.05, gain=0.35)
pay = reverb(pay, rng, 2.0, 0.35)
pay = save(f"{OUT}/jungle_feetup_payoff.wav", norm_peak(fade(pay, 0, 0.6), -4))

rng = R(53)
SW = 3.0  # same slower swing as the refined whoosh
swing = rain(rng, SW, lambda t: 0.7, circular=True) * 0.8
swing += smooth_whoosh(rng, SW, SW) * 0.5
for tt, kind, pn in [(0.75, "hoo", -0.6), (2.25, "aah", 0.6)]:  # a whoop at the top of each swing
    place(swing, monkey_call(rng, kind), tt, pan=pn, gain=0.45, wrap=True)
swing = reverb(swing, rng, 1.6, 0.3, circular=True)
swing = save(f"{OUT}/jungle_feetup_swing_loop.wav", norm_peak(swing, -6))

rng = R(54)
fstop = rain(rng, 2.8, lambda t: 0.7 * np.exp(-t / 0.8) + 0.03) * 0.8  # rain eases off
place(fstop, monkey_call(rng, "hoo"), 0.4, pan=0.5, gain=0.3)
fstop = reverb(fstop, rng, 1.6, 0.3)
fstop *= np.sqrt(np.mean(swing ** 2)) / np.sqrt(np.mean(fstop[: secs(0.3)] ** 2))
fstop = save(f"{OUT}/jungle_feetup_stop.wav", fade(fstop, 0, 0.5))

# ============================================================ pose: hush + big cat purr
rng = R(61)
hush = stereo(secs(2.0))
place(hush, chirp(rng, "down", 3000), 0.1, pan=0.5, gain=0.35)
place(hush, crackle(rng, 0.5, 150, 2000, 8000) * 0.4, 0.4, pan=-0.3)
hush = save(f"{OUT}/jungle_pose_hush.wav", norm_peak(reverb(hush, rng, 1.6, 0.4), -14))

PL = 6.0
pr = purr(rng, secs(PL), loop=True)
purr_loop = pan_mono(pr, 0.15)
purr_loop = save(f"{OUT}/jungle_pose_purr_loop.wav", norm_rms(purr_loop, -24))

rel = stereo(secs(2.2))
place(rel, cat_huff(rng), 0.0, pan=0.15, gain=0.8)
for tt, kind in [(0.5, "up"), (0.62, "up"), (1.0, "trill")]:
    place(rel, chirp(rng, kind), tt, pan=rng.uniform(-0.7, 0.7), gain=0.35)
rel = save(f"{OUT}/jungle_pose_release.wav", norm_peak(reverb(rel, rng, 1.4, 0.3), -9))

# ============================================================ touch: animals gather, then all call together
rng = R(71)
TL = 4.0
n = secs(TL)
gather = insects(rng, n, loop=True, density=1.6)
gather += pan_mono(elephant_rumble(rng, TL) * 0.0, 0)  # placeholder kept silent: rumble added below with wrap
place(gather, elephant_rumble(rng, 1.6), 0.4, gain=0.25, wrap=True)
for tt, kind, pn in [(0.2, "whistle", -0.7), (1.2, "up", 0.7), (1.35, "up", 0.7), (2.3, "whistle", 0.6),
                     (3.1, "trill", -0.6)]:
    place(gather, chirp(rng, kind), tt, pan=pn, gain=0.3, wrap=True)
place(gather, monkey_call(rng, "hoo"), 2.7, pan=-0.3, gain=0.18, wrap=True)
gather = reverb(gather, rng, 1.6, 0.35, circular=True)
gather = save(f"{OUT}/jungle_touch_gather_loop.wav", norm_rms(gather, -24))

rng = R(72)
chorus = stereo(secs(5.5))
place(chorus, elephant_trumpet(rng, 1.2), 0.0, pan=0.0, gain=0.55)
for tt, kind, pn in [(0.2, "aah", -0.6), (0.4, "hoo", 0.6), (0.7, "aah", 0.3), (1.0, "hoo", -0.4)]:
    place(chorus, monkey_call(rng, kind), tt, pan=pn, gain=0.4)
for k in range(10):
    place(chorus, chirp(rng, rng.choice(["trill", "whistle", "up"])), 0.1 + 0.18 * k,
          pan=rng.uniform(-0.9, 0.9), gain=0.3)
place(chorus, pan_mono(purr(rng, secs(2.5)), 0.1) * 0.25, 0.3)
place(chorus, leaves_shake(rng, 2.0), 0.0, gain=0.25)
chorus = reverb(chorus, rng, 2.2, 0.35)
chorus = save(f"{OUT}/jungle_touch_chorus.wav", norm_peak(fade(chorus, 0, 1.0), -4))

# ============================================================ previews (with ambience underneath)
print("Previews")


def bed(seconds, amb_gain=1.0):
    reps = int(np.ceil(secs(seconds) / len(amb)))
    return np.tile(amb, (reps, 1))[: secs(seconds)] * amb_gain


def finish(x):
    pk = np.max(np.abs(x))
    return x * (10 ** (-2 / 20) / pk) if pk > 10 ** (-2 / 20) else x


def loopn(x, k):
    return np.tile(x, (k, 1))


p = bed(5.0)
for k in range(6):
    place(p, steps[k % 3], 0.5 + 0.7 * k)
save(f"{OUT}/jungle_preview_step.wav", finish(p))

p = bed(5.0)
place(p, steps[0], 0.3); place(p, jump, 1.0)
save(f"{OUT}/jungle_preview_jump.wav", finish(p))

p = bed(16.0)
place(p, steps[1], 0.3); place(p, start, 0.9)
place(p, loopn(run_loop, 2), 4.9); place(p, stop, 12.9)
place(p, steps[2], 14.6)
save(f"{OUT}/jungle_preview_run.wav", finish(p))

p = bed(9.0)
for k in range(3):
    place(p, kicks[k], 0.4 + 2.8 * k)
save(f"{OUT}/jungle_preview_kick.wav", finish(p))

p = bed(22.0)
place(p, kicks[0], 0.3)            # kick ... feet keep rising
place(p, build, 1.6)               # the splash drops become rain
place(p, pay, 10.5)
place(p, loopn(swing, 3), 11.9)
place(p, fstop, 20.9 - 2.8 + 0.6)
save(f"{OUT}/jungle_preview_kick_to_rain.wav", finish(p))

p = bed(21.0)
place(p, build, 0.5); place(p, pay, 9.4); place(p, loopn(swing, 3), 10.8); place(p, fstop, 19.8 - 1.6)
save(f"{OUT}/jungle_preview_feetup.wav", finish(p))

# pose: ambience dips to 25% while still, purr fades in, release brings everything back
dur = 12.0
p = bed(dur)
g = np.ones(secs(dur))
a, b = secs(1.0), secs(9.0)
g[a:a + secs(1.2)] = np.linspace(1, 0.25, secs(1.2)); g[a + secs(1.2):b] = 0.25
g[b:b + secs(1.0)] = np.linspace(0.25, 1, secs(1.0))
p *= g[:, None]
place(p, hush, 1.0)
pl = loopn(purr_loop, 2)[: secs(7.0)] * (np.minimum(np.linspace(0, 7, secs(7.0)) / 3.0, 1) ** 1.5)[:, None]
place(p, fade(pl, 0, 0.4), 2.0)
place(p, rel, 9.0)
save(f"{OUT}/jungle_preview_pose.wav", finish(p))

p = bed(11.0)
gl = loopn(gather, 2)[: secs(6.0)] * (np.linspace(0.05, 1, secs(6.0)) ** 1.5)[:, None]
place(p, fade(gl, 0, 0.5), 0.3)
place(p, chorus, 5.8)
save(f"{OUT}/jungle_preview_touch.wav", finish(p))

# ============================================================ full scene: every transition in one take
print("Scene demo")
scene = bed(70.0)
cur = 0.6
for k in range(4):
    place(scene, steps[k % 3], cur); cur += 0.65
place(scene, jump, cur); cur += 2.6
place(scene, start, cur); cur += 4.0
place(scene, run_loop, cur); cur += 4.0
place(scene, stop, cur); cur += 1.6
place(scene, steps[0], cur); cur += 1.4
place(scene, kicks[1], cur); cur += 1.3
place(scene, build, cur); cur += 8.9
place(scene, pay, cur); cur += 1.4
place(scene, loopn(swing, 2), cur); cur += 6.0
place(scene, fstop, cur); cur += 2.4
# pose
g = np.ones(len(scene)); a = secs(cur)
g[a:a + secs(1.0)] = np.linspace(1, 0.25, secs(1.0)); g[a + secs(1.0):a + secs(8.0)] = 0.25
g[a + secs(8.0):a + secs(9.0)] = np.linspace(0.25, 1, secs(1.0))
amb_part = bed(70.0)
scene += amb_part * (g - 1)[:, None]          # dip only the ambience
place(scene, hush, cur)
pl = loopn(purr_loop, 2)[: secs(6.5)] * (np.minimum(np.linspace(0, 6.5, secs(6.5)) / 3.0, 1) ** 1.5)[:, None]
place(scene, fade(pl, 0, 0.4), cur + 1.2)
place(scene, rel, cur + 8.0); cur += 10.0
gl = loopn(gather, 2)[: secs(5.0)] * (np.linspace(0.05, 1, secs(5.0)) ** 1.5)[:, None]
place(scene, fade(gl, 0, 0.5), cur); cur += 4.8
place(scene, chorus, cur); cur += 5.5
scene = scene[: secs(cur + 1.0)]
save(f"{OUT}/jungle_scene_demo.wav", finish(fade(scene, 0.5, 1.0)))
print(f"scene length {cur + 1.0:.1f} s")

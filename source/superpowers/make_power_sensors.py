"""Superpowers x sensors: new layer sounds + a demo rendered from the shared simulated sensor session.

New sounds (existing power_* files are reused for everything else):
  power_tiptoe_a/b/c.wav        ball only: stealth mode, tiny quiet electric ticks
  power_run_spark_a/b/c.wav     one spark burst per running step (as loud as the step)
  power_hover_low_loop.wav / power_hover_high_loop.wav   air layer: low hover hum -> high, fast, louder hover
  power_land_medium.wav         short hop landing (smaller power landing)
  power_charge_zap.wav          motion spike on the ground: energy charges up and zaps
  power_arc_swing_loop.wav      gyro spin in the air: an electric arc that crackles with the swing (no whoosh)
  power_thrusters_loop.wav      toes pointed up in the air: boot thrusters fire
"""
import sys
import numpy as np

sys.path.insert(0, "/home/claude/tui")
sys.path.insert(0, "/home/claude/tui/jungle")
from jungle_lib import *  # noqa: F401,F403
import sensor_engine as E

exec(open("make_superpowers.py").read().split('print("Superpowers sounds")')[0])  # reuse bell, zap, glide, hum...

OUT = "."
R = lambda s: np.random.default_rng(s)
print("Superpowers sensor layers")

# ---- tiptoe: stealth ticks
tip = []
for i, s in enumerate((701, 702, 703)):
    rng = R(s)
    n = secs(0.35)
    x = bell(midi_hz((96, 100, 103)[i]), 0.35, 0.5) * np.exp(-np.arange(n) / SR / 0.05)
    x += 0.5 * crackle(rng, 0.35, 250, 3000, 9000) * env_ad(n, 0.002, 0.03)
    st = reverb(np.vstack([pan_mono(x / np.max(np.abs(x)), (-0.1, 0.1, 0)[i]), stereo(secs(0.2))]), rng, 0.6, 0.2)
    tip.append(save(f"{OUT}/power_tiptoe_{'abc'[i]}.wav", norm_peak(fade(st, 0, 0.08), -16)))

# ---- per-step spark bursts for running
sparks = []
for i, s in enumerate((711, 712, 713)):
    rng = R(s)
    x = zap(rng, (2400, 2800, 2600)[i], 0.14) * 0.7
    x = np.concatenate([x, np.zeros(secs(0.1))])
    x[: secs(0.24)] += 0.5 * crackle(rng, 0.24, 900, 2500, 9000) * env_ad(secs(0.24), 0.002, 0.06)
    sparks.append(save(f"{OUT}/power_run_spark_{'abc'[i]}.wav",
                       norm_peak(fade(pan_mono(x, (-0.25, 0.25, 0)[i]), 0, 0.05), -11)))

# ---- hover loops (air layer), 6 s seamless
L = 6.0
n = secs(L); t = np.arange(n) / SR
snap = lambda f: round(f * L) / L
rng = R(721)
lo = power_hum(n, snap(220), loop_s=L) * (0.75 + 0.25 * np.cos(2 * np.pi * snap(1.5) * t))
lo += 0.4 * power_hum(n, snap(110), loop_s=L)
hover_low = save(f"{OUT}/power_hover_low_loop.wav", norm_rms(reverb(pan_mono(lo, 0), rng, 1.4, 0.25, circular=True), -28))
hi = power_hum(n, snap(440), loop_s=L) * (0.65 + 0.35 * np.cos(2 * np.pi * snap(8.0) * t))
hi += 0.5 * power_hum(n, snap(220), loop_s=L) + 0.15 * np.sin(2 * np.pi * snap(1760) * t)
air = circ_noise(n, rng, 600, 3000, tilt=-1.0) * 0.35
hover_high = save(f"{OUT}/power_hover_high_loop.wav",
                  norm_rms(reverb(pan_mono(hi, 0) + pan_mono(air, 0.3), rng, 1.4, 0.25, circular=True), -19))

# ---- medium landing
rng = R(731)
lm = stereo(secs(2.0))
place(lm, thud(rng, 55, 0.9) * 0.9, 0.0)
place(lm, zap(rng, 1500, 0.18) * 0.3, 0.0, pan=-0.2)
sw = stft_noise(rng, 0.8, lambda u: 1500 * (400 / 1500) ** (u / 0.8), lambda u: 0.7, lambda u: (1 - u / 0.8) ** 2)
place(lm, pan_mono(sw, np.linspace(-0.4, 0.4, len(sw))) * 0.35, 0.0)
land_med = save(f"{OUT}/power_land_medium.wav", norm_peak(reverb(fade(lm, 0, 0.3), rng, 1.3, 0.25), -6))

# ---- charge zap (motion spike while on the ground)
rng = R(741)
cz = stereo(secs(1.6))
up = glide(180, 900, 0.55, harmonics=(1.0, 0.4, 0.2)) * np.linspace(0.2, 1, secs(0.55))
place(cz, up * 0.45, 0.0)
place(cz, crackle(rng, 0.55, 500, 2500, 9000) * np.linspace(0, 1, secs(0.55)) * 0.35, 0.0, pan=0.2)
place(cz, zap(rng, 2000, 0.25) * 0.7, 0.55)
charge = save(f"{OUT}/power_charge_zap.wav", norm_peak(reverb(fade(cz, 0, 0.3), rng, 1.2, 0.25), -7))

# ---- electric arc swing loop (3 s, follows the swing)
rng = R(751)
SW = 3.0
n = secs(SW); t = np.arange(n) / SR
swc = (1 - np.cos(2 * np.pi * 2 * t / SW)) / 2                    # two swings per loop
ph = (round(110 * SW) / SW) * t
buzz = bandpass(2 * (ph % 1) - 1, 300, 4000)
arc = (buzz * 0.6 + circ_noise(n, rng, 2000, 9000) * 0.25) * (0.25 + 0.75 * swc)
arc += crackle(rng, SW, 600, 2500, 9000) * swc ** 2 * 0.6
arc_loop = save(f"{OUT}/power_arc_swing_loop.wav",
                norm_rms(reverb(pan_mono(arc, 0.6 * np.sin(2 * np.pi * t / SW)), rng, 1.2, 0.25, circular=True), -25))

# ---- boot thrusters loop (toes up in the air), 6 s
rng = R(761)
n = secs(L); t = np.arange(n) / SR
roar = circ_noise(n, rng, 70, 900, tilt=-1.5) * (0.85 + 0.15 * np.cos(2 * np.pi * snap(11) * t))
hiss = circ_noise(n, rng, 1500, 6000, tilt=-0.5) * 0.25
thr = pan_mono(roar, -0.3) + pan_mono(np.roll(roar, n // 3), 0.3) + pan_mono(hiss, 0)
thr += pan_mono(power_hum(n, snap(82.5), loop_s=L) * 0.35, 0)
thrusters = save(f"{OUT}/power_thrusters_loop.wav", norm_rms(reverb(thr, rng, 1.2, 0.2, circular=True), -24))

kit = dict(
    step=[load(f"power_step_{c}.wav") for c in "abc"], tiptoe=tip, run_extra=sparks,
    land_med=land_med, land_big=load("power_jump.wav"), land_gentle=load("power_feetup_stop.wav"),
    kick=load("power_kick_a.wav"), lift=charge, touch=load("power_touch_teamup.wav"),
    ambience=load("power_ambience_loop.wav"), air_light=hover_low, air_heavy=hover_high, toes=thrusters,
    swing=arc_loop, run_bed=load("power_run_loop.wav"), gather=load("power_touch_close_loop.wav"),
)
print("Demo + previews")
E.render(kit, f"{OUT}/power_sensors_demo.wav", w=dict(ambience=0.7, run_bed=1.6))
E.previews(kit, f"{OUT}/power", bed=load("power_ambience_loop.wav"), bed_gain=0.4)

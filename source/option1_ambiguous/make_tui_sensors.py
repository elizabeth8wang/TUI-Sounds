"""Option 1 (ambiguous sounds) x sensors: new layer sounds + a demo from the shared simulated sensor session.

No ambience: in the ambiguous world, standing still is silent.
New sounds (existing tui_* files are reused for everything else):
  tui_tiptoe_a/b/c.wav            ball only: the snow crunch pitched up and quieter (small = high)
  tui_land_medium.wav             short hop landing: the crunch pitched down half an octave
  tui_twinkles_few_loop.wav / tui_twinkles_many_loop.wav   air layer: a few twinkles -> many
  tui_lift.wav                    motion spike on the ground: an airy rising puff
"""
import sys
import numpy as np

sys.path.insert(0, "/home/claude/tui")
sys.path.insert(0, "/home/claude/tui/jungle")
from jungle_lib import *  # noqa: F401,F403
import sensor_engine as E

OUT = "."
R = lambda s: np.random.default_rng(s)
PENTA = [0, 2, 4, 7, 9]
HIGH = [84 + o * 12 + p for o in range(2) for p in PENTA]       # C6 .. A7 pentatonic (same as feet-up)


def midi_hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def bell(freq, dur=1.2, amp=1.0):
    t = np.arange(secs(dur)) / SR
    x = np.zeros_like(t)
    for ratio, a, dec in [(1.0, 1.0, 1.6), (2.76, 0.35, 3.5), (5.40, 0.15, 6.0)]:
        if freq * ratio < SR / 2 - 1000:
            x += a * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-dec * t)
    return x * np.minimum(t / 0.002, 1) * amp


def repitch(st, semis):
    """Tape-style pitch change (shorter + higher, or longer + lower)."""
    r = 2 ** (semis / 12)
    n = int(len(st) / r)
    idx = np.arange(n) * r
    return np.stack([np.interp(idx, np.arange(len(st)), st[:, c]) for c in range(2)], axis=1)


print("Option 1 sensor layers")
step = load("tui_step.wav")
steps = [step, repitch(step, 0.5), repitch(step, -0.5)]          # tiny pitch variation so steps aren't identical

tip = []
for i, semi in enumerate((6, 7, 9)):
    x = repitch(step, semi)
    x = np.stack([lowpass(x[:, c], 9000) for c in range(2)], axis=1)
    tip.append(save(f"{OUT}/tui_tiptoe_{'abc'[i]}.wav", norm_peak(fade(x, 0, 0.05), -16)))

rng = R(801)
lm = repitch(step, -6)
lm = np.vstack([lm, stereo(secs(0.6))])
land_med = save(f"{OUT}/tui_land_medium.wav", norm_peak(reverb(fade(lm, 0, 0.3), rng, 1.4, 0.25), -6))


def twinkle_loop(rng, L, count):
    buf = stereo(secs(L))
    times = np.sort(rng.uniform(0, L, count))
    for tt in times:
        m = HIGH[rng.integers(len(HIGH))]
        place(buf, bell(midi_hz(m), 1.4, rng.uniform(0.5, 1.0)), tt, pan=rng.uniform(-0.7, 0.7), wrap=True)
    return reverb(buf, rng, 2.0, 0.35, circular=True)


rng = R(811)
few = save(f"{OUT}/tui_twinkles_few_loop.wav", norm_rms(twinkle_loop(rng, 6.0, 5), -32))
many = save(f"{OUT}/tui_twinkles_many_loop.wav", norm_rms(twinkle_loop(rng, 6.0, 30), -22))

# airy rising puff (ambiguous: could be wind, magic, a spring)
rng = R(821)
N = 2048; HOP = 256; D = 0.9
freqs = np.fft.rfftfreq(N, 1 / SR); win = np.hanning(N)
nf = int(D * SR / HOP) + 1
outp = np.zeros((nf - 1) * HOP + N)
for i in range(nf):
    u = i * HOP / SR / D
    fc = 300 * (2400 / 300) ** u
    mag = np.exp(-0.5 * (np.log2(np.maximum(freqs, 20) / fc) / 0.6) ** 2)
    mag[freqs < 60] = 0
    fr = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(freqs))), N) * win
    outp[i * HOP: i * HOP + N] += fr * np.sin(np.pi * min(u, 1)) ** 1.5
puff = outp[N // 2: N // 2 + secs(D)]
puff = pan_mono(puff / np.max(np.abs(puff)), np.linspace(-0.3, 0.3, len(puff)))
lift = save(f"{OUT}/tui_lift.wav", norm_peak(reverb(np.vstack([puff, stereo(secs(0.6))]), rng, 1.2, 0.25), -9))

kit = dict(
    step=steps, tiptoe=tip, run_extra=None,
    land_med=land_med, land_big=load("tui_jump.wav"), land_gentle=step,
    kick=load("tui_kick_a.wav"), lift=lift, touch=load("tui_touch_swell.wav"),
    ambience=None, air_light=few, air_heavy=many, toes=load("tui_feetup_swing_loop.wav"),
    swing=load("tui_feetup_whoosh_only_loop.wav"), run_bed=load("tui_run_loop.wav"),
    gather=load("tui_touch_hum_loop.wav"),
)
print("Demo + previews")
E.render(kit, f"{OUT}/tui_sensors_demo.wav", w=dict(run_bed=1.8, toes=0.7, gather=3.0))
E.previews(kit, f"{OUT}/tui")

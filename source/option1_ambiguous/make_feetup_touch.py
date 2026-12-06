"""Tui sounds for 'feet up' and 'touching feet', synthesized (no license needed).

Feet up
  tui_feetup_hint_loop.wav  - sparse, quiet twinkles (seamless loop). Wizard fades it UP as a foot rises.
  tui_feetup_payoff.wav     - sparkly cascade when both feet are fully up in the air.
Touching feet
  tui_touch_hum_loop.wav    - soft 'magnet' hum (seamless loop). Wizard fades it UP as feet get closer.
  tui_touch_swell.wav       - warm harmonic swell when feet touch.
Previews (listening only)
  tui_feetup_preview.wav, tui_touch_preview.wav
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, sosfilt

SR = 44100
rng = np.random.default_rng(21)

# C major pentatonic (Orff-style: any notes sound good together)
def midi_hz(m):
    return 440 * 2 ** ((m - 69) / 12)

PENTA = [0, 2, 4, 7, 9]
HIGH_NOTES = [84 + o * 12 + p for o in range(2) for p in PENTA]  # C6..A7


def bell(freq, dur=1.2, amp=1.0):
    """Small glockenspiel-like tone: inharmonic partials, fast decay."""
    t = np.arange(int(dur * SR)) / SR
    partials = [(1.0, 1.0, 1.6), (2.76, 0.35, 3.5), (5.40, 0.15, 6.0), (8.93, 0.06, 9.0)]
    x = np.zeros_like(t)
    for ratio, a, dec in partials:
        f = freq * ratio
        if f < SR / 2 - 1000:
            x += a * np.sin(2 * np.pi * f * t) * np.exp(-dec * t)
    x *= np.minimum(t / 0.002, 1)
    return x * amp


def reverb_ir(rt60, lowpass_hz=6000):
    n = int((rt60 + 0.1) * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.91 * t / rt60)
    ir = sosfilt(butter(2, lowpass_hz, "low", fs=SR, output="sos"), ir)
    return ir / np.sqrt(np.sum(ir ** 2))


def add_reverb(st, rt60, wet, circular=False):
    ir = reverb_ir(rt60)
    out = np.zeros_like(st)
    for c in range(2):
        if circular:  # wrap the tail around so the loop stays seamless
            n = len(st)
            full = fftconvolve(st[:, c], ir)
            w = np.zeros(n)
            for k in range(0, len(full), n):
                w[: len(full[k:k + n])] += full[k:k + n]
            out[:, c] = w
        else:
            out[:, c] = fftconvolve(st[:, c], ir)[: len(st)]
    out *= np.max(np.abs(st)) / (np.max(np.abs(out)) + 1e-12)
    return (1 - wet) * st + wet * out


def place(buf, x, start, pan, wrap=False):
    ang = (pan + 1) * np.pi / 4
    n = len(buf)
    idx = np.arange(start, start + len(x))
    if wrap:
        idx %= n
    else:
        keep = idx < n
        idx, x = idx[keep], x[keep]
    np.add.at(buf[:, 0], idx, x * np.cos(ang))
    np.add.at(buf[:, 1], idx, x * np.sin(ang))


def norm_peak(x, db):
    return x / (np.max(np.abs(x)) + 1e-12) * 10 ** (db / 20)


def norm_rms(x, db):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 10 ** (db / 20)


def save(path, x):
    x = np.clip(x, -1, 1)
    wavfile.write(path, SR, (x * 32767).astype(np.int16))
    pk = 20 * np.log10(np.max(np.abs(x)))
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)))
    print(f"{path}: {len(x) / SR:.2f} s, peak {pk:.1f} dBFS, rms {rms:.1f} dBFS")


# ---------------- Feet up: hint loop ----------------
L = 6.0
hint = np.zeros((int(L * SR), 2))
times = np.sort(rng.uniform(0, L, 13))  # denser: ~2 twinkles per second
for tt in times:
    note = rng.choice(HIGH_NOTES)
    place(hint, bell(midi_hz(note), 1.4, rng.uniform(0.5, 1.0)), int(tt * SR), rng.uniform(-0.7, 0.7), wrap=True)
hint = add_reverb(hint, 1.8, 0.4, circular=True)
hint = norm_peak(hint, -13)  # quiet but noticeable: it's a hint
save("tui_feetup_hint_loop.wav", hint)

# ---------------- Feet up: payoff cascade ----------------
dur = 4.0
pay = np.zeros((int(dur * SR), 2))
n_notes = 22
for i in range(n_notes):
    tt = 1.4 * (i / n_notes) ** 0.8 + rng.uniform(-0.02, 0.02)
    # rising run through the scale, with a little randomness
    note = HIGH_NOTES[min(len(HIGH_NOTES) - 1, int(i / n_notes * len(HIGH_NOTES)) + rng.integers(0, 2))]
    pan = np.sin(i * 0.9) * 0.8  # sparkles swirl left/right
    place(pay, bell(midi_hz(note), 2.0, 0.6 + 0.4 * i / n_notes), int(max(tt, 0) * SR), pan)
# a soft high shimmer pad underneath (C6 + G6)
t = np.arange(len(pay)) / SR
pad = (np.sin(2 * np.pi * midi_hz(84) * t) + 0.6 * np.sin(2 * np.pi * midi_hz(91) * t))
pad *= np.minimum(t / 0.4, 1) * np.exp(-np.maximum(t - 1.2, 0) / 0.9) * 0.12
pay += np.stack([pad, pad], axis=1)
pay = add_reverb(pay, 2.2, 0.45)
pay[-int(0.3 * SR):] *= np.linspace(1, 0, int(0.3 * SR))[:, None]
pay = norm_peak(pay, -5)
save("tui_feetup_payoff.wav", pay)

# ---------------- Touch: magnet hum loop ----------------
L = 4.0
n = int(L * SR)
t = np.arange(n) / SR


def loopf(f):  # snap frequency to whole cycles per loop so it repeats seamlessly
    return round(f * L) / L


hum = np.zeros((n, 2))
voices = [(midi_hz(48), 1.0), (midi_hz(55), 0.55), (midi_hz(60), 0.35)]  # C3, G3, C4: open, consonant
for f, a in voices:
    for c, det in enumerate((-0.25, 0.25)):  # slight detune L/R -> slow beating, 'alive' wobble
        ff = loopf(f + det)
        hum[:, c] += a * np.sin(2 * np.pi * ff * t + rng.uniform(0, 2 * np.pi))
# breathy layer: noise band around C4, seamless because we build it circularly
noise = rng.standard_normal(n)
spec = np.fft.rfft(noise)
fr = np.fft.rfftfreq(n, 1 / SR)
spec *= np.exp(-0.5 * (np.log2(np.maximum(fr, 20) / 260) / 0.4) ** 2)
breath = np.fft.irfft(spec, n)
breath /= np.max(np.abs(breath))
hum += 0.12 * np.stack([breath, np.roll(breath, n // 3)], axis=1)
# magnetic pulse: gentle swell twice per loop
lfo = 0.8 + 0.2 * np.sin(2 * np.pi * 2 / L * t)
hum *= lfo[:, None]
hum = norm_rms(hum, -26)
save("tui_touch_hum_loop.wav", hum)

# ---------------- Touch: warm swell ----------------
dur = 5.0
n = int(dur * SR)
t = np.arange(n) / SR
swell = np.zeros((n, 2))
chord = [48, 60, 64, 67, 72, 76]  # C major, spread out: warm and resolved
env = (1 - np.exp(-t / 0.35)) * np.exp(-np.maximum(t - 1.0, 0) / 1.4)
for i, m in enumerate(chord):
    f = midi_hz(m)
    a = 1.0 / (1 + 0.35 * i)
    for c, det in enumerate((-0.6, 0.6)):
        tone = np.sin(2 * np.pi * (f + det) * t) + 0.3 * np.sin(2 * np.pi * 2 * (f + det) * t)
        swell[:, c] += a * tone
swell *= env[:, None]
# a few gentle bells on top as the swell blooms: 'something answering'
for k, m in enumerate([84, 88, 91, 96]):
    place(swell, bell(midi_hz(m), 2.0, 0.25), int((0.35 + 0.22 * k) * SR), (-1) ** k * 0.5)
swell = add_reverb(swell, 2.5, 0.4)
swell[-int(0.4 * SR):] *= np.linspace(1, 0, int(0.4 * SR))[:, None]
swell = norm_peak(swell, -4)
save("tui_touch_swell.wav", swell)


# ---------------- Previews ----------------
def ramp_loop(loop, seconds, start_db, end_db):
    reps = int(np.ceil(seconds * SR / len(loop)))
    x = np.tile(loop, (reps, 1))[: int(seconds * SR)]
    g = 10 ** (np.linspace(start_db, end_db, len(x)) / 20)
    return x * g[:, None]


def mix_at(base, x, start_s):
    i = int(start_s * SR)
    out = np.zeros((max(len(base), i + len(x)), 2))
    out[: len(base)] += base
    out[i:i + len(x)] += x
    return out


# feet up: hint fades in over 5 s as the foot rises, payoff when both feet are up
fp = ramp_loop(hint, 9.0, -18, 0)  # slower build, audible from the start
fp[-int(0.3 * SR):] *= np.linspace(1, 0.3, int(0.3 * SR))[:, None]
fp = mix_at(fp, pay, 8.8)
save("tui_feetup_preview.wav", np.clip(fp, -1, 1))

# touch: hum fades in over 5 s as feet get closer, swell on contact
tp = ramp_loop(hum, 5.0, -30, 0)
tp[-int(0.5 * SR):] *= np.linspace(1, 0, int(0.5 * SR))[:, None]
tp = mix_at(tp, swell, 4.8)
save("tui_touch_preview.wav", np.clip(tp, -1, 1))

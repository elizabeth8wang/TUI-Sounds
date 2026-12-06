"""Tui 'kick': a quick swish that ends in a small spray of twinkles (synthesized, no license needed).

  tui_kick_a.wav, tui_kick_b.wav, tui_kick_c.wav - three slight variations (rotate so repeats don't sound robotic)
  tui_kick_preview.wav - the three kicks one after another (listening only)
Kept smaller than the feet-up chime on purpose: 3 to 4 twinkles, no big cascade.
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, sosfilt

SR = 44100
N_FFT, HOP = 1024, 128
freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
win = np.hanning(N_FFT)
PENTA = [0, 2, 4, 7, 9]
HIGH = [84 + o * 12 + p for o in range(2) for p in PENTA]  # same twinkle notes as feet up (C6..A7)


def midi_hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def bell(freq, dur, amp):
    t = np.arange(int(dur * SR)) / SR
    x = np.zeros_like(t)
    for ratio, a, dec in [(1.0, 1.0, 1.8), (2.76, 0.35, 4.0), (5.40, 0.15, 7.0)]:
        if freq * ratio < SR / 2 - 1000:
            x += a * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-dec * t)
    return x * np.minimum(t / 0.002, 1) * amp


def swish(rng, dur=0.32):
    """Fast rising noise sweep: the foot cutting through the air."""
    n_frames = int(dur * SR / HOP) + 1
    out = np.zeros((n_frames - 1) * HOP + N_FFT)
    for i in range(n_frames):
        p = i / (n_frames - 1)
        fc = 600 * (2600 / 600) ** (p ** 0.7)
        level = np.sin(np.pi * min(p * 1.15, 1)) ** 1.5  # quick swell, quick release
        octs = np.log2(np.maximum(freqs, 20) / fc)
        mag = np.exp(-0.5 * (octs / 0.55) ** 2)
        mag[freqs < 80] = 0
        frame = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(freqs))), N_FFT) * win
        out[i * HOP: i * HOP + N_FFT] += frame * level
    return out / np.max(np.abs(out))


def place(buf, x, start, pan):
    ang = (pan + 1) * np.pi / 4
    j = min(len(buf), start + len(x))
    buf[start:j, 0] += x[: j - start] * np.cos(ang)
    buf[start:j, 1] += x[: j - start] * np.sin(ang)


def reverb(st, rng, rt60=1.3, wet=0.35):
    n = int((rt60 + 0.1) * SR)
    t = np.arange(n) / SR
    ir = sosfilt(butter(2, 6000, "low", fs=SR, output="sos"), rng.standard_normal(n) * np.exp(-6.91 * t / rt60))
    ir /= np.sqrt(np.sum(ir ** 2))
    out = np.stack([fftconvolve(st[:, c], ir)[: len(st)] for c in range(2)], axis=1)
    out *= np.max(np.abs(st)) / (np.max(np.abs(out)) + 1e-12)
    return (1 - wet) * st + wet * out


def make_kick(seed, side):
    rng = np.random.default_rng(seed)
    buf = np.zeros((int(1.8 * SR), 2))
    sw = swish(rng)
    # swish moves across (from the kicking foot outwards)
    sw_st = np.zeros((len(sw), 2))
    pan = np.linspace(-0.3 * side, 0.5 * side, len(sw))
    ang = (pan + 1) * np.pi / 4
    sw_st[:, 0], sw_st[:, 1] = sw * np.cos(ang), sw * np.sin(ang)
    buf[: len(sw_st)] += sw_st * 0.9
    # small spray of twinkles where the kick ends
    n_tw = rng.integers(3, 5)
    notes = rng.choice(HIGH[3:], size=n_tw, replace=False)
    for k, m in enumerate(sorted(notes)):
        tt = 0.20 + 0.07 * k + rng.uniform(-0.015, 0.015)
        place(buf, bell(midi_hz(m), 1.2, 0.55 - 0.08 * k), int(tt * SR), side * rng.uniform(0.1, 0.8))
    buf = reverb(buf, rng)
    buf[-int(0.4 * SR):] *= np.linspace(1, 0, int(0.4 * SR))[:, None]
    buf[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))[:, None]
    return buf / np.max(np.abs(buf)) * 10 ** (-6 / 20)


def save(path, x):
    x = np.clip(x, -1, 1)
    wavfile.write(path, SR, (x * 32767).astype(np.int16))
    print(f"{path}: {len(x) / SR:.2f} s, peak {20 * np.log10(np.max(np.abs(x))):.1f} dBFS, "
          f"rms {20 * np.log10(np.sqrt(np.mean(x ** 2))):.1f} dBFS")


kicks = [make_kick(s, side) for s, side in [(1, 1), (2, -1), (3, 1)]]
for name, k in zip("abc", kicks):
    save(f"tui_kick_{name}.wav", k)

prev = np.zeros((int(6.0 * SR), 2))
for i, k in enumerate(kicks):
    place(prev[:, :], k[:, 0] * 0, 0, 0)  # no-op keeps shapes explicit
    s = int((0.2 + 1.9 * i) * SR)
    prev[s:s + len(k)] += k[: len(prev) - s]
save("tui_kick_preview.wav", prev)

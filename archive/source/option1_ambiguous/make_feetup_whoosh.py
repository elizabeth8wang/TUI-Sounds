"""Feet up, swing + whoosh version: chiming runs AND an airy whoosh on each pass of the swinging feet.

  tui_feetup_swing_whoosh_loop.wav - 2 s seamless loop: the chime loop plus two whooshes per cycle
                                     (one each way), panning with the chimes.
  tui_feetup_preview_whoosh.wav    - build -> chime -> 3 swing+whoosh loops -> ring-out (listening only).
Uses files made by make_feetup_v3.py; does not change them.
"""
import numpy as np
from scipy.io import wavfile

SR = 44100
N_FFT, HOP = 2048, 256
rng = np.random.default_rng(404)
freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
win = np.hanning(N_FFT)
L = 3.0  # slower swings: one swoosh every 1.5 s (chime loop will be re-timed to match)


def load(p):
    sr, x = wavfile.read(p)
    return x.astype(np.float64) / 32767


def whoosh_cycle(seconds):
    """Noise whoosh whose band and level rise and fall twice per 2 s cycle (one swoosh per pass)."""
    n_frames = int(seconds * SR / HOP) + 1
    out = np.zeros((n_frames - 1) * HOP + N_FFT)
    ctr = np.arange(n_frames) * HOP / SR
    for i, t in enumerate(ctr):
        ph = 2 * np.pi * 2 * t / L              # two passes per cycle
        swoop = (1 - np.cos(ph)) / 2            # 0 -> 1 -> 0 each pass
        fc = 450 * (1200 / 450) ** swoop        # gentler pitch rise for a smoother sweep
        bw = 0.65 + 0.15 * swoop                # wider, softer band
        level = 0.22 + 0.78 * swoop             # softer peaks, no hard gaps
        octs = np.log2(np.maximum(freqs, 20) / fc)
        mag = np.exp(-0.5 * (octs / bw) ** 2)  # no hiss layer: smoother
        mag[freqs < 60] = 0
        frame = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(freqs))), N_FFT) * win
        out[i * HOP: i * HOP + N_FFT] += frame * level
    out = out[N_FFT // 2: N_FFT // 2 + int(seconds * SR)]
    return out / np.max(np.abs(out))


# seamless: render a bit more than one cycle and crossfade the extra into the start
X = int(0.25 * SR)
n = int(L * SR)
w = whoosh_cycle(L + 0.25 + 0.05)
mono = w[:n].copy()
fi = np.sqrt(np.linspace(0, 1, X))
mono[:X] = w[:X] * fi + w[n:n + X] * np.sqrt(1 - fi ** 2)

# pan follows the chimes: they sweep with sin(2*pi*t/L)
t = np.arange(n) / SR
pan = 0.6 * np.sin(2 * np.pi * t / L)
ang = (pan + 1) * np.pi / 4
whoosh = np.stack([mono * np.cos(ang), mono * np.sin(ang)], axis=1)

# whoosh on its own (for refining)
solo = whoosh / np.max(np.abs(whoosh)) * 10 ** (-6 / 20)
wavfile.write("tui_feetup_whoosh_only_loop.wav", SR, (np.clip(solo, -1, 1) * 32767).astype(np.int16))
wavfile.write("tui_feetup_whoosh_only_preview.wav", SR, (np.clip(np.tile(solo, (4, 1)), -1, 1) * 32767).astype(np.int16))
print("whoosh solo: 2 s loop + 8 s preview, seam jump", round(float(np.abs(solo[0] - solo[-1]).max()), 4))

chimes = load("tui_feetup_swing_loop.wav")
# whoosh sits under the chimes (about 6 dB quieter in level)
whoosh *= np.sqrt(np.mean(chimes ** 2)) / np.sqrt(np.mean(whoosh ** 2)) * 10 ** (-6 / 20)
loop = chimes + whoosh
peak = np.max(np.abs(loop))
if peak > 10 ** (-4 / 20):
    loop *= 10 ** (-4 / 20) / peak


def save(path, x):
    x = np.clip(x, -1, 1)
    wavfile.write(path, SR, (x * 32767).astype(np.int16))
    print(f"{path}: {len(x) / SR:.2f} s, peak {20 * np.log10(np.max(np.abs(x))):.1f} dBFS, "
          f"rms {20 * np.log10(np.sqrt(np.mean(x ** 2))):.1f} dBFS")


save("tui_feetup_swing_whoosh_loop.wav", loop)
print("seam jump", round(float(np.abs(loop[0] - loop[-1]).max()), 4))

# preview
build, pay, stop = load("tui_feetup_build.wav"), load("tui_feetup_payoff.wav"), load("tui_feetup_swing_stop.wav")
prev = np.zeros((int(25 * SR), 2))


def put(x, at):
    i = int(at * SR)
    prev[i:i + len(x)] += x[: len(prev) - i]


put(build, 0.0)
put(pay, 8.8)
for k in range(3):
    put(loop, 10.2 + k * L)
put(stop, 10.2 + 3 * L)
prev = prev[: int((10.2 + 3 * L + 1.8) * SR)]
pk = np.max(np.abs(prev))
if pk > 10 ** (-3 / 20):
    prev *= 10 ** (-3 / 20) / pk
save("tui_feetup_preview_whoosh.wav", prev)

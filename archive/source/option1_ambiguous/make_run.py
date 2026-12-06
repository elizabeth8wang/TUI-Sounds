"""Build Tui 'run' sound: an airy whoosh that rises, then loops while kids keep running.

Files:
  tui_run_start.wav  - 4 s rise (low, soft -> higher, fuller). Play once when running begins.
  tui_run_loop.wav   - 4 s seamless loop at full intensity, gently swirling L<->R. Loop while running.
  tui_run_stop.wav   - 1.2 s tail that fades out. Play when running stops.
  tui_run_preview.wav - start + 2 loops + stop, just for listening.
Synthesized from filtered noise (no license needed).
"""
import numpy as np
from scipy.io import wavfile

SR = 44100
N_FFT = 2048
HOP = 512
rng = np.random.default_rng(11)
freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
win = np.hanning(N_FFT)


def whoosh(fc, bw, level, pan):
    """STFT-synthesized noise; per-frame band centre fc (Hz), width bw (octaves), level, pan (-1..1)."""
    n_frames = len(fc)
    out = np.zeros((n_frames - 1) * HOP + N_FFT)
    for i in range(n_frames):
        # gaussian band on a log-frequency axis, plus a little airy hiss on top
        octs = np.log2(np.maximum(freqs, 20) / fc[i])
        mag = np.exp(-0.5 * (octs / bw[i]) ** 2) + 0.012 * (freqs > 2500) * (2500 / np.maximum(freqs, 2500))
        mag[freqs < 60] = 0
        phase = rng.uniform(0, 2 * np.pi, len(freqs))
        frame = np.fft.irfft(mag * np.exp(1j * phase), N_FFT) * win
        out[i * HOP: i * HOP + N_FFT] += frame * level[i]
    out /= np.max(np.abs(out)) + 1e-12
    # per-sample pan (equal power)
    p = np.interp(np.arange(len(out)), np.arange(n_frames) * HOP + N_FFT // 2, pan)
    ang = (p + 1) * np.pi / 4
    return np.stack([out * np.cos(ang), out * np.sin(ang)], axis=1)


def frames(seconds):
    return int(seconds * SR / HOP) + 1


def smooth(t):
    return t * t * (3 - 2 * t)  # ease in/out


LOOP_S, XF_S = 4.0, 0.5
PEAK_FC, PEAK_LEVEL = 1400.0, 1.0

# ---- start: rise over 4 s ----
n = frames(4.0)
t = smooth(np.linspace(0, 1, n))
start = whoosh(
    fc=300 * (PEAK_FC / 300) ** t,
    bw=0.35 + 0.25 * t,
    level=0.15 + 0.85 * t,
    pan=np.zeros(n),
)

# ---- loop: periodic swirl, made seamless with a crossfade ----
n = frames(LOOP_S + XF_S)
ph = 2 * np.pi * np.arange(n) * HOP / SR / LOOP_S  # one full cycle per loop
loop_raw = whoosh(
    fc=PEAK_FC * 2 ** (0.25 * np.sin(ph)),
    bw=0.6 + 0.1 * np.sin(2 * ph),
    level=PEAK_LEVEL * (0.9 + 0.1 * np.sin(ph + 1)),
    pan=0.5 * np.sin(ph),
)
L, X = int(LOOP_S * SR), int(XF_S * SR)
loop = loop_raw[:L].copy()
fade_in = np.sqrt(np.linspace(0, 1, X))[:, None]
loop[:X] = loop_raw[:X] * fade_in + loop_raw[L:L + X] * np.sqrt(1 - fade_in ** 2)

# ---- stop: fall and fade over 1.2 s ----
n = frames(1.2)
t = np.linspace(0, 1, n)
stop = whoosh(
    fc=PEAK_FC * (500 / PEAK_FC) ** t,
    bw=0.6 - 0.2 * t,
    level=(1 - t) ** 2,
    pan=np.zeros(n),
)
fo = np.linspace(1, 0, len(stop)) ** 1.5
stop = stop * fo[:, None]


def match_level(x, ref_rms):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * ref_rms


# loudness: loop sits under the step/jump (about -22 dBFS RMS)
target = 10 ** (-22 / 20)
loop = match_level(loop, target)
# start and stop scaled so their loudest part matches the loop
start *= target / np.sqrt(np.mean(start[-SR // 2:] ** 2))
stop *= target / np.sqrt(np.mean(stop[: SR // 4] ** 2))
# tiny fades at file edges to avoid clicks (loop edges are already continuous)
for x in (start,):
    x[: int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))[:, None]


def save(path, x):
    x = np.clip(x, -1, 1)
    wavfile.write(path, SR, (x * 32767).astype(np.int16))
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)))
    print(f"{path}: {len(x) / SR:.2f} s, peak {20 * np.log10(np.max(np.abs(x))):.1f} dBFS, rms {rms:.1f} dBFS")


save("tui_run_start.wav", start)
save("tui_run_loop.wav", loop)
save("tui_run_stop.wav", stop)

# preview: short crossfades at the joins, like a player would do
def join(a, b, xf=0.05):
    k = int(xf * SR)
    w = np.linspace(0, 1, k)[:, None]
    return np.concatenate([a[:-k], a[-k:] * (1 - w) + b[:k] * w, b[k:]])

preview = join(join(join(start, loop), loop), stop)
save("tui_run_preview.wav", preview)

# seam check: jump in level across the loop boundary
edge = np.concatenate([loop[-2205:], loop[:2205]])
print("loop seam RMS before/after (dB):",
      round(20 * np.log10(np.sqrt(np.mean(loop[-2205:] ** 2))), 1),
      round(20 * np.log10(np.sqrt(np.mean(loop[:2205] ** 2))), 1))

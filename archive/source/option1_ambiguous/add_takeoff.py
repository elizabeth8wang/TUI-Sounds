"""Bake fading running crunches into the start of the run sound ('takeoff').

Reads tui_step.wav and tui_run_start.wav (made by make_run.py), writes:
  tui_run_start.wav   - crunches at running pace that fade out as the whoosh rises
  tui_run_preview.wav - takeoff + 2 loops + stop
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample

SR = 44100


def load(path):
    sr, x = wavfile.read(path)
    assert sr == SR
    return x.astype(np.float64) / 32767


step = load("tui_step.wav")[:, 0]
start = load("tui_run_start.wav")  # stereo
loop = load("tui_run_loop.wav")
stop = load("tui_run_stop.wav")

# running pace: a step every 0.3 s, fading over ~1.8 s; small pitch changes so it doesn't sound robotic
times = [0.00, 0.30, 0.60, 0.90, 1.20, 1.50]
gains = [1.00, 0.80, 0.60, 0.40, 0.22, 0.10]
shifts = [0.0, -0.7, 0.5, -0.4, 0.6, -0.3]  # semitones
pans = [-0.2, 0.2, -0.2, 0.2, -0.2, 0.2]    # alternate left/right foot, subtly

rng = np.random.default_rng(3)
out = start.copy()
for t, g, s, p in zip(times, gains, shifts, pans):
    st = resample(step, int(len(step) / 2 ** (s / 12)))
    st = st[: int(0.45 * SR)]  # running steps are shorter: trim the tail
    st[-int(0.08 * SR):] *= np.linspace(1, 0, int(0.08 * SR))
    st *= g * (0.92 + 0.16 * rng.random())
    ang = (p + 1) * np.pi / 4
    i = int(t * SR)
    j = min(len(out), i + len(st))
    out[i:j, 0] += st[: j - i] * np.cos(ang) * np.sqrt(2)
    out[i:j, 1] += st[: j - i] * np.sin(ang) * np.sqrt(2)

peak = np.max(np.abs(out))
if peak > 10 ** (-3 / 20):
    out *= 10 ** (-3 / 20) / peak


def save(path, x):
    x = np.clip(x, -1, 1)
    wavfile.write(path, SR, (x * 32767).astype(np.int16))
    print(f"{path}: {len(x) / SR:.2f} s, peak {20 * np.log10(np.max(np.abs(x))):.1f} dBFS")


save("tui_run_start.wav", out)


def join(a, b, xf=0.05):
    k = int(xf * SR)
    w = np.linspace(0, 1, k)[:, None]
    return np.concatenate([a[:-k], a[-k:] * (1 - w) + b[:k] * w, b[k:]])


preview = join(join(join(out, loop), loop), stop)
# a landing step right after the stop tail, so the preview shows "touching down"
land = np.zeros((int(0.4 * SR) + len(step), 2))
land[int(0.15 * SR): int(0.15 * SR) + len(step)] = np.stack([step, step], axis=1)
preview = np.concatenate([preview, land])
save("tui_run_preview.wav", preview)

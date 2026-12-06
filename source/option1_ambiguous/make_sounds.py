"""Build Tui step and jump sounds from InspectorJ's 'Footsteps, Snow, A.wav'.

Step: one isolated step, pitched down slightly, light reverb, faded ends.
Jump: the same step pitched down an octave, long reverb tail, quiet low rumble underneath.
"""
import subprocess
import numpy as np
from scipy.signal import resample, fftconvolve, butter, sosfilt
from scipy.io import wavfile

SR = 44100
SRC = "src.wav"
STEP_START, STEP_END = 9.19, 9.61  # seconds: one clean step in the source

rng = np.random.default_rng(7)


def load_mono(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def pitch_down(x, semitones):
    """Tape-style pitch shift: lower pitch also makes the sound slower and heavier."""
    factor = 2 ** (semitones / 12)  # < 1 for down
    return resample(x, int(len(x) / factor))


def fade(x, fade_in_s, fade_out_s):
    x = x.copy()
    n_in, n_out = int(fade_in_s * SR), int(fade_out_s * SR)
    if n_in:
        x[:n_in] *= np.linspace(0, 1, n_in)
    if n_out:
        x[-n_out:] *= np.linspace(1, 0, n_out) ** 2
    return x


def reverb(x, rt60, wet, tail_s, lowpass_hz=None):
    """Simple synthetic room: exponentially decaying noise impulse response."""
    n = int((rt60 + 0.2) * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.91 * t / rt60)
    if lowpass_hz:
        ir = sosfilt(butter(2, lowpass_hz, "low", fs=SR, output="sos"), ir)
    ir /= np.sqrt(np.sum(ir ** 2))
    padded = np.concatenate([x, np.zeros(int(tail_s * SR))])
    wet_sig = fftconvolve(padded, ir)[: len(padded)]
    wet_sig *= np.max(np.abs(padded)) / (np.max(np.abs(wet_sig)) + 1e-12)
    return (1 - wet) * padded + wet * wet_sig


def normalize(x, peak_db):
    return x / (np.max(np.abs(x)) + 1e-12) * 10 ** (peak_db / 20)


def save(path, x):
    x = np.clip(x, -1, 1)
    stereo = np.stack([x, x], axis=1)
    wavfile.write(path, SR, (stereo * 32767).astype(np.int16))
    print(f"{path}: {len(x) / SR:.2f} s, peak {20 * np.log10(np.max(np.abs(x))):.1f} dBFS")


src = load_mono(SRC)
step_raw = src[int(STEP_START * SR): int(STEP_END * SR)]
step_raw = step_raw - np.mean(step_raw)
step_raw = fade(step_raw, 0.004, 0.12)

# --- Step: -3 semitones, light short reverb ---
step = pitch_down(step_raw, -3)
step = reverb(step, rt60=0.6, wet=0.18, tail_s=0.35)
step = fade(step, 0.0, 0.15)
step = normalize(step, -6)
save("tui_step.wav", step)

# --- Jump: -12 semitones (one octave), long dark reverb, quiet low rumble ---
jump = pitch_down(step_raw, -12)
jump = sosfilt(butter(2, 3000, "low", fs=SR, output="sos"), jump)  # soften the crunch
jump = reverb(jump, rt60=2.6, wet=0.45, tail_s=2.4, lowpass_hz=1500)

# low rumble: filtered noise swelling in and fading out under the impact
n = len(jump)
t = np.arange(n) / SR
rumble = sosfilt(butter(4, [30, 120], "band", fs=SR, output="sos"), rng.standard_normal(n))
env = np.minimum(t / 0.05, 1) * np.exp(-t / 0.9)
rumble = rumble / np.max(np.abs(rumble)) * env * np.max(np.abs(jump)) * 0.35
jump = jump + rumble
jump = fade(jump, 0.0, 0.6)
jump = normalize(jump, -3)
save("tui_jump.wav", jump)

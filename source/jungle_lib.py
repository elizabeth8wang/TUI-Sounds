"""Synthesis helpers for the Tui jungle theme. Everything is generated from noise, sines and filters
(no recordings, no licenses). Stereo buffers are numpy arrays of shape (n, 2) at 44.1 kHz."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, lfilter, fftconvolve

SR = 44100


# ---------------------------------------------------------------- basics
def secs(s):
    return int(round(s * SR))


def stereo(n):
    return np.zeros((n, 2))


def pan_mono(x, pan):
    """pan: scalar or per-sample array in [-1, 1], equal power."""
    ang = (np.asarray(pan) + 1) * np.pi / 4
    return np.stack([x * np.cos(ang), x * np.sin(ang)], axis=1)


def place(buf, x, start_s, pan=0.0, gain=1.0, wrap=False):
    """Add mono x (or stereo x) into buf at start_s. wrap=True wraps past the end (for seamless loops)."""
    st = x if x.ndim == 2 else pan_mono(x, pan)
    st = st * gain
    n = len(buf)
    i0 = secs(start_s)
    idx = np.arange(i0, i0 + len(st))
    if wrap:
        idx %= n
        np.add.at(buf, idx, st)
    else:
        keep = (idx >= 0) & (idx < n)
        buf[idx[keep]] += st[keep]
    return buf


def bandpass(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)


def lowpass(x, hz, order=2):
    return sosfilt(butter(order, hz, "low", fs=SR, output="sos"), x)


def highpass(x, hz, order=2):
    return sosfilt(butter(order, hz, "high", fs=SR, output="sos"), x)


def circ_noise(n, rng, lo, hi, tilt=0.0):
    """Band-limited noise built in the frequency domain: it loops seamlessly."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    mask = ((f >= lo) & (f <= hi)).astype(float)
    if tilt:
        mask *= (np.maximum(f, 1) / max(lo, 1)) ** tilt
    x = np.fft.irfft(spec * mask, n)
    return x / (np.max(np.abs(x)) + 1e-12)


def env_ad(n, attack_s, decay_s):
    t = np.arange(n) / SR
    return np.minimum(t / max(attack_s, 1e-4), 1) * np.exp(-np.maximum(t - attack_s, 0) / decay_s)


def fade(st, fin_s=0.0, fout_s=0.0):
    st = st.copy()
    a, b = secs(fin_s), secs(fout_s)
    if a:
        st[:a] *= np.linspace(0, 1, a)[:, None]
    if b:
        st[-b:] *= (np.linspace(1, 0, b) ** 1.5)[:, None]
    return st


def reverb(st, rng, rt60=1.2, wet=0.25, lp=5000, circular=False):
    n_ir = secs(rt60 + 0.1)
    t = np.arange(n_ir) / SR
    ir = lowpass(rng.standard_normal(n_ir) * np.exp(-6.91 * t / rt60), lp)
    ir /= np.sqrt(np.sum(ir ** 2))
    out = np.zeros_like(st)
    for c in range(2):
        full = fftconvolve(st[:, c], ir)
        if circular:
            n = len(st)
            acc = np.zeros(n)
            for k in range(0, len(full), n):
                seg = full[k:k + n]
                acc[: len(seg)] += seg
            out[:, c] = acc
        else:
            out[:, c] = full[: len(st)]
    out *= (np.max(np.abs(st)) + 1e-12) / (np.max(np.abs(out)) + 1e-12)
    return (1 - wet) * st + wet * out


def norm_peak(x, db):
    return x / (np.max(np.abs(x)) + 1e-12) * 10 ** (db / 20)


def norm_rms(x, db):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 10 ** (db / 20)


def save(path, x, quiet=False):
    x = np.clip(x, -1, 1)
    wavfile.write(path, SR, (x * 32767).astype(np.int16))
    if not quiet:
        pk = 20 * np.log10(np.max(np.abs(x)) + 1e-12)
        rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
        print(f"  {path}: {len(x) / SR:.2f} s, peak {pk:.1f}, rms {rms:.1f} dBFS")
    return x


def load(path):
    _, x = wavfile.read(path)
    return x.astype(np.float64) / 32767


# ---------------------------------------------------------------- textures
def crackle(rng, dur, rate, lo=1500, hi=9000, grain_ms=(1.5, 6)):
    """Many tiny clicks: dry leaves, twigs."""
    n = secs(dur)
    x = np.zeros(n)
    count = rng.poisson(rate * dur)
    for _ in range(count):
        g = secs(rng.uniform(*grain_ms) / 1000)
        grain = rng.standard_normal(g) * np.exp(-np.linspace(0, 5, g))
        i = rng.integers(0, max(1, n - g))
        x[i:i + g] += grain * rng.uniform(0.3, 1.0)
    return bandpass(x, lo, hi)


def leaf_step(rng):
    """One footstep in dry leaves: soft low thump + crackle burst."""
    dur = 0.42
    n = secs(dur)
    t = np.arange(n) / SR
    thump = lowpass(rng.standard_normal(n), 300) * env_ad(n, 0.005, 0.05) * 0.8
    cr = crackle(rng, dur, 900, 1200, 8000) * env_ad(n, 0.01, 0.09)
    cr2 = crackle(rng, dur, 250, 2500, 9500) * env_ad(n, 0.08, 0.06)  # leaves settling
    x = thump + cr + 0.6 * cr2
    x *= np.minimum(t / 0.003, 1)
    return x / np.max(np.abs(x))


def leaves_shake(rng, dur=1.4):
    n = secs(dur)
    x = crackle(rng, dur, 2200, 1500, 9000) * env_ad(n, 0.02, dur / 3)
    x += 0.3 * bandpass(rng.standard_normal(n), 2000, 7000) * env_ad(n, 0.02, dur / 4)
    return x / np.max(np.abs(x))


def thud(rng, f0=48, dur=1.6):
    n = secs(dur)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.6 * np.exp(-t / 0.04))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_ad(n, 0.003, 0.35)
    knock = lowpass(rng.standard_normal(n), 900) * env_ad(n, 0.001, 0.03)
    return (body + 0.7 * knock) / np.max(np.abs(body + 0.7 * knock))


def drop(rng, f0=None, amp=1.0):
    """Water drop / plink: a tiny bubble whose pitch rises quickly (Minnaert-style)."""
    f0 = f0 or rng.uniform(1100, 2600)
    dur = 0.09
    n = secs(dur)
    t = np.arange(n) / SR
    f = f0 * (1 + 2.2 * t / dur)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.018)
    click = rng.standard_normal(n) * np.exp(-t / 0.002) * 0.05
    return lowpass(x + click, 7000) * amp


def rain_texture(rng, dur, rate_fn, hiss_fn, circular=False):
    """Drops placed by a rate curve (drops/s vs time) plus a soft hiss whose level follows hiss_fn."""
    n = secs(dur)
    buf = stereo(n)
    grid = np.linspace(0, dur, 2000)
    cum = np.cumsum(np.array([rate_fn(g) for g in grid])) * (dur / 2000)
    k = 0
    while k + 0.5 < cum[-1]:
        tt = float(np.interp(k + 0.5, cum, grid)) + rng.uniform(-0.01, 0.01)
        place(buf, drop(rng, amp=rng.uniform(0.35, 1.0)), tt % dur if circular else tt,
              pan=rng.uniform(-0.9, 0.9), wrap=circular)
        k += 1
    hiss = circ_noise(n, rng, 1200, 8000, tilt=-0.8) if circular else lowpass(bandpass(rng.standard_normal(n), 1200, 8000), 5000)
    hiss = hiss / np.max(np.abs(hiss))
    lvl = np.array([hiss_fn(i / SR) for i in range(0, n, 441)])
    lvl = np.interp(np.arange(n), np.arange(0, n, 441), lvl)
    buf += np.stack([hiss * lvl, np.roll(hiss, n // 3) * lvl], axis=1) * 0.14
    return buf


def splash(rng):
    """River splash: a burst of watery noise + a cluster of bubbles."""
    dur = 0.9
    n = secs(dur)
    body = bandpass(rng.standard_normal(n), 250, 5000) * env_ad(n, 0.012, 0.14)
    body += 0.5 * bandpass(rng.standard_normal(n), 4000, 11000) * env_ad(n, 0.005, 0.06)
    buf = pan_mono(body / np.max(np.abs(body)), 0)
    for _ in range(26):
        place(buf, drop(rng, f0=rng.uniform(500, 1800), amp=rng.uniform(0.15, 0.45)),
              rng.uniform(0.02, 0.45), pan=rng.uniform(-0.6, 0.6))
    return buf


def wing_flaps(rng, n_flaps=9, rate=11, pan_from=0.0, pan_to=0.9):
    dur = n_flaps / rate + 0.2
    n = secs(dur)
    x = np.zeros(n)
    for k in range(n_flaps):
        g = secs(0.05)
        i = min(max(0, secs(k / rate + rng.uniform(-0.006, 0.006))), n - g)
        flap = lowpass(rng.standard_normal(g), 2200) * np.hanning(g)
        x[i:i + g] += flap * (1 - 0.7 * k / n_flaps)
    return pan_mono(x / np.max(np.abs(x)), np.linspace(pan_from, pan_to, n))


# ---------------------------------------------------------------- creatures
def chirp(rng, kind="up", base=None):
    """Bird call: FM sine sweeps. kind: up, down, trill, whistle, alarm."""
    base = base or rng.uniform(2200, 4200)
    if kind == "trill":
        parts = [chirp(rng, "up", base * rng.uniform(0.95, 1.05)) for _ in range(rng.integers(4, 8))]
        gap = secs(0.045)
        out = np.zeros(sum(len(p) for p in parts) + gap * len(parts))
        i = 0
        for p in parts:
            out[i:i + len(p)] += p * 0.8
            i += len(p) // 2 + gap // 2
        return out[: i + len(parts[-1])]
    if kind == "alarm":  # sharp repeated tsk-tsk
        out = np.zeros(secs(0.5))
        for k in range(4):
            c = chirp(rng, "down", base * 1.2)[: secs(0.05)]
            out[secs(0.11 * k): secs(0.11 * k) + len(c)] += c
        return out
    dur = {"up": 0.09, "down": 0.1, "whistle": 0.32}[kind]
    n = secs(dur)
    t = np.arange(n) / SR
    if kind == "up":
        f = base * (0.75 + 0.5 * t / dur)
    elif kind == "down":
        f = base * (1.3 - 0.5 * t / dur)
    else:  # whistle: up then down, with vibrato
        f = base * 0.6 * (1 + 0.25 * np.sin(np.pi * t / dur)) * (1 + 0.02 * np.sin(2 * np.pi * 28 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) + 0.15 * np.sin(2 * ph)
    return x * np.sin(np.pi * t / dur) ** 1.2


def _formant_voice(f0_curve, formants, rng, breath=0.08):
    """Glottal-ish pulse source through resonators: a stylized animal voice."""
    n = len(f0_curve)
    ph = np.cumsum(f0_curve) / SR
    src = 2 * (ph % 1.0) - 1  # sawtooth
    src += breath * rng.standard_normal(n)
    out = np.zeros(n)
    for fc, bw, g in formants:
        r = np.exp(-np.pi * bw / SR)
        a = [1, -2 * r * np.cos(2 * np.pi * fc / SR), r * r]
        out += g * lfilter([1 - r], a, src)
    return out


def monkey_call(rng, kind="hoo"):
    """Stylized monkey: 'hoo-hoo' (rising, rounded) or 'aah' (excited, open, higher)."""
    if kind == "hoo":
        segs, out = rng.integers(2, 4), []
        for k in range(segs):
            d = rng.uniform(0.13, 0.18)
            n = secs(d)
            t = np.arange(n) / SR
            f0 = (380 + 90 * k) * (1 + 0.35 * t / d)
            v = _formant_voice(f0, [(380, 90, 1.0), (900, 140, 0.4), (2400, 300, 0.08)], rng)
            out += [v * np.sin(np.pi * t / d) ** 0.7, np.zeros(secs(0.05))]
        x = np.concatenate(out)
    else:
        d = rng.uniform(0.28, 0.4)
        n = secs(d)
        t = np.arange(n) / SR
        f0 = rng.uniform(650, 800) * (1 + 0.25 * np.sin(np.pi * t / d)) * (1 + 0.03 * np.sin(2 * np.pi * 22 * t))
        x = _formant_voice(f0, [(850, 120, 1.0), (1300, 160, 0.6), (2800, 350, 0.15)], rng, 0.12)
        x *= np.sin(np.pi * t / d) ** 0.6
    x = highpass(x, 200)
    return x / np.max(np.abs(x))


def elephant_trumpet(rng, dur=1.1):
    n = secs(dur)
    t = np.arange(n) / SR
    f0 = 420 * (1 + 0.45 * np.sin(np.pi * np.minimum(t / (dur * 0.7), 1))) * (1 + 0.015 * np.sin(2 * np.pi * 7 * t))
    v = _formant_voice(f0, [(700, 160, 1.0), (1450, 200, 0.7), (2600, 300, 0.35)], rng, 0.2)
    v = np.tanh(2.2 * v / np.max(np.abs(v)))
    v *= np.minimum(t / 0.06, 1) * np.exp(-np.maximum(t - dur * 0.6, 0) / 0.15)
    return v / np.max(np.abs(v))


def elephant_rumble(rng, dur=1.2):
    n = secs(dur)
    t = np.arange(n) / SR
    f0 = 28 + 4 * np.sin(np.pi * t / dur)
    v = _formant_voice(f0, [(120, 60, 1.0), (300, 90, 0.4)], rng, 0.05)
    v *= np.sin(np.pi * t / dur)
    return v / np.max(np.abs(v))


def purr(rng, n, pulse_hz=24.0, breath_s=(1.3, 1.7), loop=False):
    """Big cat purr: low noise gated at ~24 Hz, louder on the out-breath, slightly higher on the in-breath."""
    cyc = sum(breath_s)
    t = np.arange(n) / SR
    if loop:  # snap rates so the loop repeats cleanly
        L = n / SR
        cyc = L / max(1, round(L / cyc))
        pulse_hz = round(pulse_hz * L) / L
    ph = (t % cyc) / cyc
    # smooth breathing: louder on the out-breath, a lighter, higher layer on the in-breath (no hard steps)
    out_w = 0.5 - 0.5 * np.cos(2 * np.pi * ph)          # 0 at cycle start/end, 1 mid-cycle
    noise = circ_noise(n, rng, 40, 700, tilt=-1.0) if loop else lowpass(rng.standard_normal(n), 600)
    gate = (0.5 + 0.5 * np.cos(2 * np.pi * pulse_hz * t)) ** 3
    x = noise * gate * (0.55 + 0.45 * out_w)
    hi = circ_noise(n, rng, 300, 1400) if loop else bandpass(rng.standard_normal(n), 300, 1400)
    x += 0.2 * (1 - out_w) * gate * hi / (np.max(np.abs(hi)) + 1e-12)
    return x / np.max(np.abs(x))


def cat_huff(rng):
    n = secs(0.35)
    x = bandpass(rng.standard_normal(n), 150, 1800) * env_ad(n, 0.01, 0.08)
    return x / np.max(np.abs(x))


def insects(rng, n, loop=True, density=1.0):
    """Crickets and a soft cicada buzz. Built to loop seamlessly when loop=True."""
    L = n / SR
    buf = stereo(n)
    t = np.arange(n) / SR
    for c in range(int(3 * density) + 1):
        f = rng.uniform(3800, 5200)
        rate = round(rng.uniform(1.6, 2.6) * L) / L  # chirps per second, whole number per loop
        pulses = rng.integers(2, 4)
        x = np.zeros(n)
        for k in range(int(rate * L)):
            for p in range(pulses):
                st = k / rate + p * 0.035 + c * 0.13
                g = secs(0.022)
                tg = np.arange(g) / SR
                tone = np.sin(2 * np.pi * f * tg) * np.hanning(g)
                idx = (secs(st) + np.arange(g)) % n
                x[idx] += tone
        place(buf, x * rng.uniform(0.3, 0.6), 0, pan=rng.uniform(-0.8, 0.8), wrap=True)
    buzz = circ_noise(n, rng, 5500, 8000) if loop else bandpass(rng.standard_normal(n), 5500, 8000)
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * (round(0.3 * L) / L if loop else 0.3) * t)
    buf += pan_mono(buzz * 0.12 * swell * density, 0.3)
    return buf


# ---------------------------------------------------------------- rain (continuous, not individual drops)
def rain(rng, dur, intensity_fn, circular=False):
    """Rain on leaves as one texture: thousands of tiny taps whose density follows intensity (0..1),
    a softer patter of bigger drops on broad leaves, and a hiss that thickens as it pours."""
    n = secs(dur)
    t = np.arange(n) / SR
    inten = np.array([intensity_fn(x) for x in t[::441]])
    inten = np.interp(np.arange(n), np.arange(0, n, 441)[: len(inten)], inten)

    def taps(rate_max, lo, hi, grain_s, amp):
        hits = (rng.random(n) < rate_max * inten / SR) * rng.uniform(0.3, 1.0, n)
        g = secs(grain_s)
        kern = rng.standard_normal(g) * np.exp(-np.linspace(0, 6, g))
        if circular:
            spec = np.fft.rfft(hits) * np.fft.rfft(np.pad(kern, (0, n - g)))
            x = np.fft.irfft(spec, n)
        else:
            x = fftconvolve(hits, kern)[:n]
        return bandpass(x, lo, hi) * amp

    fine = taps(1800, 2500, 8000, 0.003, 1.0)       # tiny drops on small leaves (quieter now)
    patter = taps(320, 500, 3000, 0.022, 1.0)       # rain hitting broad leaves: audible taps
    for x in (fine, patter):
        x /= (np.max(np.abs(x)) + 1e-12)
    # individual raindrops you can pick out: soft, low 'plips' scattered through the rain
    drips = np.zeros(n)
    hits = np.where(rng.random(n) < 14 * inten / SR)[0]
    for h in hits:
        d = drop(rng, f0=rng.uniform(450, 1300), amp=rng.uniform(0.25, 0.8))
        idx = (h + np.arange(len(d))) % n if circular else h + np.arange(len(d))
        keep = idx < n
        np.add.at(drips, idx[keep], d[keep])
    drips /= (np.max(np.abs(drips)) + 1e-12)
    hiss = circ_noise(n, rng, 900, 6000, tilt=-0.9) if circular else bandpass(rng.standard_normal(n), 900, 6000)
    hiss /= np.max(np.abs(hiss))
    mono_l = 0.25 * fine + 0.7 * patter + 0.45 * drips + 0.12 * hiss * inten ** 1.5
    mono_r = (0.25 * np.roll(fine, n // 3) + 0.7 * np.roll(patter, n // 5) + 0.45 * np.roll(drips, n // 2)
              + 0.12 * np.roll(hiss, n // 7) * inten ** 1.5)
    st = np.stack([mono_l, mono_r], axis=1)
    if circular:  # soften the top without breaking the loop: filter two copies, keep the second
        y = np.stack([lowpass(np.concatenate([st[:, c], st[:, c]]), 7500) for c in range(2)], axis=1)
        return y[n:]
    return np.stack([lowpass(st[:, c], 7500) for c in range(2)], axis=1)


def wood_knock(rng, f_base=170, amp=1.0):
    """Kicking a tree trunk: a deep, hollow wooden thunk (a few damped resonances)."""
    n = secs(0.9)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for ratio, a, dec in [(1.0, 1.0, 0.16), (2.3, 0.6, 0.09), (3.9, 0.35, 0.05), (6.2, 0.15, 0.03)]:
        x += a * np.sin(2 * np.pi * f_base * ratio * t + rng.uniform(0, 6.28)) * np.exp(-t / dec)
    x += 0.4 * lowpass(rng.standard_normal(n), 1500) * np.exp(-t / 0.01)   # the hit itself
    x *= np.minimum(t / 0.001, 1)
    return x / np.max(np.abs(x)) * amp


def big_step(rng, size=1.0):
    """A big, natural footstep on the jungle floor (no synth tones): a heavy, soft body thump made of
    filtered noise, a big leaf crunch pitched down, and leaves settling. size 0.5 = medium, 1.0 = huge."""
    from scipy.signal import resample
    dur = 1.6
    n = secs(dur)
    t = np.arange(n) / SR
    body = lowpass(rng.standard_normal(n), 140 + 60 * (1 - size), 4) * env_ad(n, 0.006, 0.07 + 0.08 * size)
    body /= np.max(np.abs(body))
    low = lowpass(rng.standard_normal(n), 60, 2) * env_ad(n, 0.01, 0.15 + 0.2 * size)
    low /= np.max(np.abs(low))
    crunch = leaf_step(rng)
    crunch = resample(crunch, int(len(crunch) * 2 ** ((5 + 4 * size) / 12)))  # pitched down: a heavier foot
    x = np.zeros(n)
    x += body * 1.0 + low * (0.6 * size)
    x[: min(n, len(crunch))] += crunch[:n] * 0.7
    settle = crackle(rng, dur, 400 * size, 1200, 7000) * env_ad(n, 0.08, 0.25 * size + 0.05)
    x += settle / (np.max(np.abs(settle)) + 1e-12) * 0.25
    x *= np.minimum(t / 0.002, 1)
    return x / np.max(np.abs(x))

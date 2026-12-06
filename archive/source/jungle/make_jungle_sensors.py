"""Jungle x sensors: new layer sounds + a demo rendered from simulated sensor streams.

Hardware per shoe: 2x FSR402 (heel, ball of foot), MPU-6050 (accel + gyro), VL53L1X time-of-flight,
Seeed XIAO ESP32-C6. Each sensor reading drives its own sound layer; layers stack.

New sounds made here (existing jungle files are reused for everything else):
  jungle_tiptoe_a/b/c.wav   ball pressed, heel up: tiny twig snaps, quiet and high
  jungle_frog_a/b.wav       heel pressed, toes up: a frog croaks
  jungle_rain_light_loop.wav / jungle_rain_heavy_loop.wav   the air layer, crossfaded by airborne time
  jungle_land_medium.wav    landing after a short hop (between a step and the elephant stomp)
  jungle_birds_flush.wav    motion spike: birds burst out of the trees
  jungle_vine_swoosh_loop.wav   gyro rotation speed: swinging on vines
  jungle_monkeys_loop.wav   toes pointing up while in the air: monkeys chatter above
"""
import numpy as np
from jungle_lib import *  # noqa: F401,F403
from jungle_lib import _formant_voice

OUT = "."
R = lambda s: np.random.default_rng(s)


def smooth_whoosh(rng, dur, period, lo=450, hi=1200, floor=0.22):
    N_FFT, HOP = 2048, 256
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    win = np.hanning(N_FFT)
    total = dur + 0.3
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
    n, X = secs(dur), secs(0.25)
    y = out[:n].copy()
    fi = np.sqrt(np.linspace(0, 1, X))
    y[:X] = out[:X] * fi + out[n:n + X] * np.sqrt(1 - fi ** 2)
    t = np.arange(n) / SR
    return pan_mono(y / np.max(np.abs(y)), 0.6 * np.sin(2 * np.pi * t / period))


def frog(rng, f0=95):
    """'Rib-bit': two short buzzy pulses through a throaty formant."""
    parts = []
    for k, (d, ff) in enumerate([(0.09, f0), (0.13, f0 * 1.15)]):
        n = secs(d)
        t = np.arange(n) / SR
        v = _formant_voice(np.full(n, ff), [(450, 120, 1.0), (1100, 200, 0.5), (2300, 300, 0.15)], rng, 0.05)
        v *= (0.5 + 0.5 * np.cos(2 * np.pi * 28 * t)) ** 2 * np.sin(np.pi * t / d)
        parts += [v, np.zeros(secs(0.06))]
    x = highpass(np.concatenate(parts), 150)
    return x / np.max(np.abs(x))


print("New layer sounds")
# ---- tiptoe: ball of foot only
tiptoe = []
for i, s in enumerate((501, 502, 503)):
    rng = R(s)
    n = secs(0.3)
    x = crackle(rng, 0.3, 300, 3000, 9500) * env_ad(n, 0.003, 0.03)
    x += 0.3 * crackle(rng, 0.3, 120, 2500, 7000) * env_ad(n, 0.05, 0.05)
    st = reverb(np.vstack([pan_mono(x / np.max(np.abs(x)), (-0.1, 0.1, 0)[i]), stereo(secs(0.2))]), rng, 0.5, 0.15)
    tiptoe.append(save(f"{OUT}/jungle_tiptoe_{'abc'[i]}.wav", norm_peak(fade(st, 0, 0.08), -16)))

# ---- rain loops (air layer), 6 s seamless
rng = R(521)
rain_light = save(f"{OUT}/jungle_rain_light_loop.wav", norm_rms(rain(rng, 6.0, lambda t: 0.2, circular=True), -32))
rain_heavy = save(f"{OUT}/jungle_rain_heavy_loop.wav", norm_rms(rain(rng, 6.0, lambda t: 0.95, circular=True), -22))

# ---- medium landing (short hop)
rng = R(531)
lm = stereo(secs(1.6))
place(lm, big_step(rng, 0.5), 0.0, gain=1.0)
land_med = save(f"{OUT}/jungle_land_medium.wav", norm_peak(reverb(fade(lm, 0, 0.3), rng, 1.2, 0.25), -6))

# ---- leaf rustle burst: one per running step (leaves move with the feet)
rng = R(535)
rustles = []
for i in range(3):
    st = pan_mono(leaves_shake(rng, 0.5), (-0.25, 0.25, 0.0)[i])
    rustles.append(save(f"{OUT}/jungle_run_rustle_{'abc'[i]}.wav", norm_peak(fade(st, 0, 0.1), -10)))

# ---- birds flush (motion spike)
rng = R(541)
bf = stereo(secs(2.2))
place(bf, wing_flaps(rng, 12, 13, -0.1, -0.9), 0.0, gain=0.6)
place(bf, wing_flaps(rng, 11, 12, 0.1, 0.9), 0.08, gain=0.5)
place(bf, chirp(rng, "alarm", 3800), 0.15, pan=-0.6, gain=0.35)
place(bf, chirp(rng, "alarm", 4300), 0.4, pan=0.6, gain=0.3)
birds = save(f"{OUT}/jungle_birds_flush.wav", norm_peak(reverb(fade(bf, 0, 0.4), rng, 1.4, 0.3), -7))

# ---- vine swoosh loop (gyro)
rng = R(551)
vine = save(f"{OUT}/jungle_vine_swoosh_loop.wav", norm_rms(smooth_whoosh(rng, 3.0, 3.0), -24))

# ---- monkeys loop (toes up while airborne)
rng = R(561)
ML = 6.0
mk = stereo(secs(ML))
for tt, kind, pn in [(0.3, "hoo", -0.6), (1.4, "aah", 0.5), (2.6, "hoo", 0.2), (3.5, "aah", -0.4), (4.7, "hoo", 0.7)]:
    place(mk, monkey_call(rng, kind), tt, pan=pn, gain=0.6, wrap=True)
monkeys = save(f"{OUT}/jungle_monkeys_loop.wav", norm_rms(reverb(mk, rng, 1.8, 0.35, circular=True), -26))

# ================================================================ simulated sensor session
print("Sensor-driven demo")
CR = 100                       # control rate (Hz)
T = 44.0
nC = int(T * CR)
tc = np.arange(nC) / CR
heel = np.zeros(nC); ball = np.zeros(nC)   # FSR pressure 0..1
energy = np.zeros(nC)                      # accel motion energy 0..1
spin = np.zeros(nC)                        # gyro rotation speed 0..1
pitch_up = np.zeros(nC)                    # toes pointing up 0..1
tof_cm = np.full(nC, 200.0)                # distance to partner (cm)
events = []                                # (time, label) for the timeline


def seg(a, b):
    return (tc >= a) & (tc < b)


def presses(a, b, period, dur, target, level=1.0):
    for s0 in np.arange(a, b, period):
        target[seg(s0, s0 + dur)] = level


# 0-4 s walking: heel then ball on each step
presses(0.3, 4.0, 0.55, 0.22, heel); presses(0.38, 4.0, 0.55, 0.22, ball)
energy[seg(0, 4)] = 0.3; events.append((0.3, "walking: heel + ball presses"))
# 4-7 s tiptoe: ball only
presses(4.2, 7.0, 0.6, 0.25, ball, 0.6); energy[seg(4, 7)] = 0.15; events.append((4.2, "tiptoe: ball only"))
# 7-9 s rocking back on heels, toes up
presses(7.2, 9.0, 0.55, 0.22, heel); presses(7.28, 9.0, 0.55, 0.22, ball); energy[seg(7, 9)] = 0.3
events.append((7.2, "walking again"))
# 9-13 s standing still
heel[seg(9, 13)] = 0.8; ball[seg(9, 13)] = 0.8; energy[seg(9, 13)] = 0.02; events.append((9.0, "standing still (no sound of its own)"))
# 13.0-13.6 s jump (both off), land 13.6
energy[seg(12.9, 13.1)] = 1.0; events.append((13.0, "jump: both feet off for 0.6 s"))
heel[seg(13.6, 14.0)] = 1.0; ball[seg(13.6, 14.0)] = 1.0
# 14-20 s running
presses(14.2, 20.0, 0.3, 0.12, heel); presses(14.25, 20.0, 0.3, 0.12, ball)
energy[seg(14, 20)] = 0.9; energy[seg(14, 14.6)] = np.linspace(0.3, 0.9, int(0.6 * CR)); events.append((14.2, "running"))
energy[seg(20, 21)] = np.linspace(0.9, 0.1, CR); heel[seg(20.3, 21.4)] = 0.8; ball[seg(20.3, 21.4)] = 0.8
# 21.4 kick: foot in the air + accel spike
energy[seg(21.6, 21.7)] = 1.0; events.append((21.6, "kick: foot off the ground + sharp spike"))
# 22-31 lying down, feet up in the air (FSRs zero), swinging 25-31, toes up
spin[seg(25, 31)] = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * (tc[seg(25, 31)] - 25) / 3.0))
pitch_up[seg(23, 31)] = 0.9; energy[seg(25, 31)] = 0.4
events.append((22.0, "lying down, feet in the air")); events.append((25.0, "swinging feet"))
# 31 feet down
heel[seg(31, 34)] = 0.7; ball[seg(31, 34)] = 0.7; events.append((31.0, "feet back down"))
# 33-40 partner comes closer (ToF), touch at 40
tof_cm[seg(33, 40)] = np.linspace(180, 12, int(7 * CR)); tof_cm[seg(40, 44)] = 5
heel[seg(34, 44)] = 0.7; ball[seg(34, 44)] = 0.7
events.append((33.0, "partner's foot coming closer (ToF)")); events.append((40.0, "feet touch"))

# ---------------- feature logic (what the ESP32 would compute)
# this shoe vs the other shoe (the two ESP32s share readings over ESP-NOW / BLE)
this_down = (heel > 0.15) | (ball > 0.15)
other_down = np.ones(nC, bool)                     # the other foot supports walking, tiptoe, running, kicks
other_down[seg(13.0, 13.6)] = False                # jump: both feet off
other_down[seg(22.0, 31.0)] = False                # lying with both feet in the air
on_ground = this_down | other_down                 # at least one foot down
both_off = ~on_ground
air_time = np.zeros(nC)
for i in range(1, nC):
    air_time[i] = 0 if on_ground[i] else air_time[i - 1] + 1 / CR
still_time = np.zeros(nC)
for i in range(1, nC):
    still = this_down[i] and other_down[i] and energy[i] < 0.05
    still_time[i] = still_time[i - 1] + 1 / CR if still else 0


def rising(x, th=0.15):
    return np.where((x[1:] > th) & (x[:-1] <= th))[0] + 1


oneshots = []  # (time, sound, gain)
step_files = [load(f"jungle_step_{c}.wav") for c in "abc"]
k = 0
for i in rising(heel):                       # heel strike = a step (unless it's a landing)
    if air_time[i - 1] > 0.15:
        continue
    oneshots.append((tc[i], step_files[k % 3], 1.0))
    if energy[i] > 0.4:                       # running: leaves rustle with each step, as loud as the step
        oneshots.append((tc[i] + 0.01, rustles[k % 3], energy[i]))
    k += 1
for i in rising(ball):                       # ball only = tiptoe
    if heel[i] < 0.15 and air_time[i - 1] <= 0.15:
        oneshots.append((tc[i], tiptoe[k % 3], 1.0)); k += 1
for i in np.where(on_ground[1:] & ~on_ground[:-1])[0] + 1:   # landings sized by air time
    a = air_time[i - 1]
    if 0.15 < a <= 0.4:
        oneshots.append((tc[i], land_med, 1.0))
    elif 0.4 < a < 0.8:                    # big natural stomp
        oneshots.append((tc[i], load("jungle_jump.wav"), 1.0))
    elif a >= 0.8:
        oneshots.append((tc[i], step_files[0], 1.0))           # gentle touchdown after floating
spike_i = np.where((energy[1:] >= 0.99) & (energy[:-1] < 0.99))[0] + 1
for i in spike_i:
    if not this_down[i]:                     # spike while this foot is up = kick the tree
        oneshots.append((tc[i], load("jungle_kick_a.wav"), 1.0))
    else:
        oneshots.append((tc[i] + 0.3, birds, 0.9))           # big take-off = birds burst out
touch_i = np.where((tof_cm[1:] < 12) & (tof_cm[:-1] >= 12))[0] + 1
for i in touch_i:
    oneshots.append((tc[i], load("jungle_touch_chorus.wav"), 1.0))


# ---------------- continuous layer gains (smoothed like a mixer)
def smooth(x, up_s, down_s):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        rate = up_s if x[i] > y[i - 1] else down_s
        a = 1 - np.exp(-1 / (CR * rate))
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


air_amt = np.clip((air_time - 0.8) / 6.0, 0, 1)                  # rain only after 0.8 s off the ground
g_rain_l = smooth(np.where(air_time > 0.8, 1 - air_amt * 0.6, 0), 0.6, 1.5)
g_rain_h = smooth(air_amt, 0.6, 1.8)
g_monkey = smooth(((air_time > 2.0) & (pitch_up > 0.5)).astype(float), 1.5, 1.0)
g_vine = smooth(spin * (air_time > 0.8), 0.3, 0.6)
g_run = smooth(np.clip((energy - 0.4) / 0.5, 0, 1) * on_ground, 0.5, 0.6) * 0.3  # quiet bed; the rustles carry it
g_amb = np.ones(nC)  # standing still makes no sound of its own
g_gather = smooth(np.clip((150 - tof_cm) / 140, 0, 1) * (tof_cm >= 12), 0.4, 0.8)

n = secs(T)


def bed(path_or_arr):
    x = load(path_or_arr) if isinstance(path_or_arr, str) else path_or_arr
    reps = int(np.ceil(n / len(x)))
    return np.tile(x, (reps, 1))[:n]


def gain_curve(g):
    return np.interp(np.arange(n) / SR, tc, g)[:, None]


mix = bed("jungle_ambience_loop.wav") * gain_curve(g_amb)
mix += bed(rain_light) * gain_curve(g_rain_l) * 1.4
mix += bed(rain_heavy) * gain_curve(g_rain_h)
mix += bed(monkeys) * gain_curve(g_monkey)
mix += bed(vine) * gain_curve(g_vine) * 0.8
mix += bed("jungle_run_loop.wav") * gain_curve(g_run)
mix += bed("jungle_touch_gather_loop.wav") * gain_curve(g_gather)
for t0, snd, g in oneshots:
    place(mix, snd * g, t0)
pk = np.max(np.abs(mix))
mix = mix * (10 ** (-2 / 20) / pk) if pk > 10 ** (-2 / 20) else mix
save(f"{OUT}/jungle_sensors_demo.wav", fade(mix, 0.3, 1.0))
print("timeline:")
for t0, lab in sorted(events):
    print(f"  {t0:5.1f} s  {lab}")
print("one-shots:", len(oneshots))

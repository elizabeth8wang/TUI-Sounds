"""Shared sensor-to-sound engine for Tui (same logic as the Jungle x sensors demo).

A 44 s simulated session of one kid (one shoe, plus the other shoe's on-ground flag shared over ESP-NOW/BLE)
is turned into sound by the rules below. Each theme passes a `kit` dict of sounds; layers stack.

Sensors per shoe: 2x FSR402 (heel, ball), MPU-6050 (accel energy, gyro spin, tilt), VL53L1X ToF (partner distance).

Rules (identical for every theme):
  heel rising edge, not a landing          -> step (rotating variations); if motion energy > 0.4 also `run_extra`
  ball rising edge with heel up            -> tiptoe
  both shoes back down after time off      -> landing sized by air time: 0.15-0.4 s medium, 0.4-0.8 s big,
                                              > 0.8 s a gentle step (floating down)
  sharp motion spike, this foot up         -> kick
  sharp motion spike, this foot down       -> lift (take-off energy)
  both shoes off > 0.8 s                    -> air layer: light loop, crossfading into heavy loop over 6 s
  toes pointed up + > 2 s in the air        -> toes loop
  gyro spin while in the air                -> swing loop, level follows spin
  motion energy > 0.4 while on the ground   -> run bed (quiet; the per-step sounds carry the run)
  ToF distance shrinking                    -> gather loop, louder as the partner gets closer
  ToF < 12 cm                               -> touch one-shot
  standing still                            -> no sound of its own
"""
import numpy as np
import sys

sys.path.insert(0, "/home/claude/tui/jungle")
from jungle_lib import SR, secs, place, fade, load, save  # noqa: E402

CR = 100
T = 44.0
nC = int(T * CR)
tc = np.arange(nC) / CR


def seg(a, b):
    return (tc >= a) & (tc < b)


def presses(a, b, period, dur, target, level=1.0):
    for s0 in np.arange(a, b, period):
        target[seg(s0, s0 + dur)] = level


# ---------------------------------------------------------------- the simulated session
heel = np.zeros(nC); ball = np.zeros(nC)
energy = np.zeros(nC); spin = np.zeros(nC); pitch_up = np.zeros(nC)
tof_cm = np.full(nC, 200.0)
presses(0.3, 4.0, 0.55, 0.22, heel); presses(0.38, 4.0, 0.55, 0.22, ball); energy[seg(0, 4)] = 0.3
presses(4.2, 7.0, 0.6, 0.25, ball, 0.6); energy[seg(4, 7)] = 0.15
presses(7.2, 9.0, 0.55, 0.22, heel); presses(7.28, 9.0, 0.55, 0.22, ball); energy[seg(7, 9)] = 0.3
heel[seg(9, 13)] = 0.8; ball[seg(9, 13)] = 0.8; energy[seg(9, 13)] = 0.02
energy[seg(12.9, 13.1)] = 1.0
heel[seg(13.6, 14.0)] = 1.0; ball[seg(13.6, 14.0)] = 1.0
presses(14.2, 20.0, 0.3, 0.12, heel); presses(14.25, 20.0, 0.3, 0.12, ball)
energy[seg(14, 20)] = 0.9; energy[seg(14, 14.6)] = np.linspace(0.3, 0.9, int(0.6 * CR))
energy[seg(20, 21)] = np.linspace(0.9, 0.1, CR); heel[seg(20.3, 21.4)] = 0.8; ball[seg(20.3, 21.4)] = 0.8
energy[seg(21.6, 21.7)] = 1.0
spin[seg(25, 31)] = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * (tc[seg(25, 31)] - 25) / 3.0))
pitch_up[seg(23, 31)] = 0.9; energy[seg(25, 31)] = 0.4
heel[seg(31, 34)] = 0.7; ball[seg(31, 34)] = 0.7
tof_cm[seg(33, 40)] = np.linspace(180, 12, int(7 * CR)); tof_cm[seg(40, 44)] = 5
heel[seg(34, 44)] = 0.7; ball[seg(34, 44)] = 0.7

this_down = (heel > 0.15) | (ball > 0.15)
other_down = np.ones(nC, bool)
other_down[seg(13.0, 13.6)] = False
other_down[seg(22.0, 31.0)] = False
on_ground = this_down | other_down
air_time = np.zeros(nC)
for i in range(1, nC):
    air_time[i] = 0 if on_ground[i] else air_time[i - 1] + 1 / CR


def rising(x, th=0.15):
    return np.where((x[1:] > th) & (x[:-1] <= th))[0] + 1


def smooth(x, up_s, down_s):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        rate = up_s if x[i] > y[i - 1] else down_s
        a = 1 - np.exp(-1 / (CR * rate))
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def render(kit, out_path, w=None):
    """kit: step(list), tiptoe(list), run_extra(list or None), land_med, land_big, land_gentle, kick, lift,
    touch, and loops: ambience(or None), air_light, air_heavy, toes, swing, run_bed, gather.
    w: optional per-layer gain multipliers."""
    w = {**dict(air_light=1.4, air_heavy=1.0, toes=1.0, swing=0.8, run_bed=1.0, gather=1.0, ambience=1.0,
                run_extra=1.0), **(w or {})}
    shots = []
    k = 0
    for i in rising(heel):
        if air_time[i - 1] > 0.15:
            continue
        shots.append((tc[i], kit["step"][k % len(kit["step"])], 1.0))
        if energy[i] > 0.4 and kit.get("run_extra"):
            shots.append((tc[i] + 0.01, kit["run_extra"][k % len(kit["run_extra"])], energy[i] * w["run_extra"]))
        k += 1
    for i in rising(ball):
        if heel[i] < 0.15 and air_time[i - 1] <= 0.15:
            shots.append((tc[i], kit["tiptoe"][k % len(kit["tiptoe"])], 1.0)); k += 1
    for i in np.where(on_ground[1:] & ~on_ground[:-1])[0] + 1:
        a = air_time[i - 1]
        if 0.15 < a <= 0.4:
            shots.append((tc[i], kit["land_med"], 1.0))
        elif 0.4 < a < 0.8:
            shots.append((tc[i], kit["land_big"], 1.0))
        elif a >= 0.8:
            shots.append((tc[i], kit["land_gentle"], 1.0))
    for i in np.where((energy[1:] >= 0.99) & (energy[:-1] < 0.99))[0] + 1:
        if not this_down[i]:
            shots.append((tc[i], kit["kick"], 1.0))
        else:
            shots.append((tc[i] + 0.05, kit["lift"], 0.9))
    for i in np.where((tof_cm[1:] < 12) & (tof_cm[:-1] >= 12))[0] + 1:
        shots.append((tc[i], kit["touch"], 1.0))

    air_amt = np.clip((air_time - 0.8) / 6.0, 0, 1)
    g = dict(
        air_light=smooth(np.where(air_time > 0.8, 1 - air_amt * 0.6, 0), 0.6, 1.5),
        air_heavy=smooth(air_amt, 0.6, 1.8),
        toes=smooth(((air_time > 2.0) & (pitch_up > 0.5)).astype(float), 1.5, 1.0),
        swing=smooth(spin * (air_time > 0.8), 0.3, 0.6),
        run_bed=smooth(np.clip((energy - 0.4) / 0.5, 0, 1) * on_ground, 0.5, 0.6) * 0.3,
        gather=smooth(np.clip((150 - tof_cm) / 140, 0, 1) * (tof_cm >= 12), 0.4, 0.8),
        ambience=np.ones(nC),
    )
    n = secs(T)
    mix = np.zeros((n, 2))
    for name, gc in g.items():
        loop = kit.get(name)
        if loop is None:
            continue
        reps = int(np.ceil(n / len(loop)))
        mix += np.tile(loop, (reps, 1))[:n] * np.interp(np.arange(n) / SR, tc, gc)[:, None] * w[name]
    for t0, snd, gn in shots:
        place(mix, snd * gn, t0)
    pk = np.max(np.abs(mix))
    mix = mix * (10 ** (-2 / 20) / pk) if pk > 10 ** (-2 / 20) else mix
    return save(out_path, fade(mix, 0.3, 1.0))


# ---------------------------------------------------------------- individual previews
def loop_for(x, seconds):
    n = secs(seconds)
    return np.tile(x, (int(np.ceil(n / len(x))), 1))[:n]


def finish(x):
    pk = np.max(np.abs(x))
    return x * (10 ** (-2 / 20) / pk) if pk > 10 ** (-2 / 20) else x


def previews(kit, prefix, bed=None, bed_gain=0.5):
    """One short listen per sensor row. `bed` (ambience) plays quietly underneath when given."""
    def base(sec):
        return loop_for(bed, sec) * bed_gain if bed is not None else np.zeros((secs(sec), 2))
    out = {}
    pv = base(4.0)                                             # step: three steps, harder press = louder
    for j, gn in enumerate((0.5, 0.75, 1.0)):
        place(pv, kit["step"][j % len(kit["step"])] * gn, 0.3 + j * 1.1)
    out["step"] = pv
    pv = base(3.5)                                             # tiptoe
    for j in range(5):
        place(pv, kit["tiptoe"][j % len(kit["tiptoe"])], 0.3 + j * 0.6)
    out["tiptoe"] = pv
    pv = base(10.0)                                            # air: light, crossfading into heavy
    n = secs(10.0); tt = np.arange(n) / SR
    amt = np.clip((tt - 1.5) / 6.0, 0, 1)[:, None]
    pv += loop_for(kit["air_light"], 10.0) * (1 - amt * 0.6) * 1.4 * np.minimum(tt / 0.8, 1)[:, None]
    pv += loop_for(kit["air_heavy"], 10.0) * amt
    out["air"] = fade(pv, 0, 1.0)
    pv = base(6.0)                                             # landings: medium, then big
    place(pv, kit["land_med"], 0.3); place(pv, kit["land_big"], 2.6)
    out["landings"] = pv
    pv = base(6.0)                                             # running: steps + per-step extras + quiet bed
    bedr = loop_for(kit["run_bed"], 6.0) * 0.3 * np.minimum(np.arange(secs(6.0)) / secs(1.0), 1)[:, None]
    pv += fade(bedr, 0, 0.8)
    for j, s0 in enumerate(np.arange(0.2, 5.6, 0.3)):
        place(pv, kit["step"][j % len(kit["step"])], s0)
        if kit.get("run_extra"):
            place(pv, kit["run_extra"][j % len(kit["run_extra"])] * 0.9, s0 + 0.01)
    out["run"] = pv
    pv = base(3.0); place(pv, kit["lift"], 0.3); out["lift"] = pv
    pv = base(3.5); place(pv, kit["kick"], 0.3); out["kick"] = pv
    sw = loop_for(kit["swing"], 9.0)                           # swing: level follows spin
    tt = np.arange(secs(9.0)) / SR
    pv = base(9.0) + sw * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * tt / 3.0)))[:, None] * np.minimum(tt / 0.8, 1)[:, None]
    out["swing"] = fade(pv, 0, 1.0)
    pv = base(8.0) + loop_for(kit["toes"], 8.0) * np.minimum(np.arange(secs(8.0)) / secs(1.5), 1)[:, None]
    out["toes"] = fade(pv, 0, 1.0)
    pv = base(9.0)                                             # partner closer, then touch
    tt = np.arange(secs(9.0)) / SR
    pv += loop_for(kit["gather"], 9.0) * np.clip(tt / 6.0, 0, 1)[:, None] * (tt < 6.0)[:, None]
    place(pv, kit["touch"], 6.0)
    out["touch"] = pv
    for k_, v in out.items():
        save(f"{prefix}_preview_{k_}.wav", finish(v), quiet=True) if "quiet" in save.__code__.co_varnames \
            else save(f"{prefix}_preview_{k_}.wav", finish(v))
    return out

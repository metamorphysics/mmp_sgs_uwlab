"""How far the nut turns and sinks in a policy step, in the port and in the source: numpy only.
    python3 tools/compare_replay_turn.py episodes.npz replayed.bin"""
import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=220)
z = np.load(sys.argv[1])
S, alive, t = z["state"], z["alive"].copy(), z["touch"]
steps, n = alive.shape
P = np.fromfile(sys.argv[2], np.float32).reshape(steps, n, 37)
alive &= np.isfinite(P).all(-1) & np.isfinite(S[1:]).all(-1) & np.isfinite(S[:-1]).all(-1)
g = t[:, 2:4]


def touching(rows):
    m = np.zeros((steps, n), bool)
    m[t[rows, 0], t[rows, 1]] = True
    b = np.zeros_like(m)
    b[1:] = m[:-1]
    return m, b


def turned(a, b):  # about the nut's own axis, [deg]
    w = a[..., 3] * b[..., 3] + (a[..., :3] * b[..., :3]).sum(-1)
    d = a[..., 3:] * b[..., :3] - b[..., 3:] * a[..., :3] - np.cross(a[..., :3], b[..., :3])
    return np.degrees(2 * np.arctan2(d[..., 2] * np.sign(w), np.abs(w)))


robot = ((g >= 1) & (g <= 16)).any(1)
on, onB = touching(robot & (g == 34).any(1))
th, thB = touching((g == 34).any(1) & (g == 35).any(1))
q0, qs, qp = S[:-1, :, 27:31], S[1:, :, 27:31], P[..., 27:31]
ts, tp = turned(q0, qs), turned(q0, qp)
zs, zp = 1000 * (S[1:, :, 26] - S[:-1, :, 26]), 1000 * (P[..., 26] - S[:-1, :, 26])
for name, m in (("held on the thread", on & onB & th & thB), ("held for a part", (on ^ onB) & th & thB), ("alone on the thread", ~on & ~onB & th & thB)):
    m = m & alive
    a, b = ts[m], tp[m]
    print(f"{name}: {m.sum()} steps; turn a step [deg]: source mean {a.mean():.3f} |turn| {np.abs(a).mean():.3f}; port mean {b.mean():.3f} "
          f"|turn| {np.abs(b).mean():.3f}; correlation {np.corrcoef(a, b)[0, 1]:.4f}; slope {np.polyfit(a, b, 1)[0]:.3f}; "
          f"off by {np.percentile(np.abs(a - b), (50, 90, 99))} (50 90 99%)")
    print(f"    sinks [mm]: source {zs[m].mean():.4f}, port {zp[m].mean():.4f}, off by {np.percentile(np.abs(zs[m] - zp[m]), (50, 90, 99))}")
    for lo, hi in ((-180, -20), (-20, -10), (-10, -3), (-3, 3), (3, 10), (10, 20), (20, 180)):
        k = (a >= lo) & (a < hi)
        if k.sum() > 20:
            print(f"      source turns {lo:4d}..{hi:4d}: {k.sum():6d}, mean {a[k].mean():8.3f}, port {b[k].mean():8.3f}, medians {np.median(a[k]):8.3f} {np.median(b[k]):8.3f}")

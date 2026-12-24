"""The same policy from the same starts, played in the port and in the source: numpy only.
    python3 tools/compare_played.py episodes.npz played.bin"""
import sys

import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=220)
z = np.load(sys.argv[1])
S, alive, fixed = z["state"], z["alive"], z["fixed"]
steps, n = alive.shape
P = np.fromfile(sys.argv[2], np.float32).reshape(steps, n, 37)
P = np.concatenate((S[:1], P))


def mul(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate((aw * bv + bw * av + np.cross(av, bv), aw * bw - (av * bv).sum(-1, keepdims=True)), -1)


conj = lambda q: q * np.array([-1, -1, -1, 1.0])  # noqa: E731
rot = lambda q, v: v + 2 * np.cross(q[..., :3], np.cross(q[..., :3], v) + q[..., 3:] * v)  # noqa: E731


def progress(X):
    bolt, c = np.broadcast_to(fixed[None, :, 10:14], X[..., 27:31].shape), np.array([0, 0, 0.019155951216816902])
    rel = mul(conj(bolt), X[..., 27:31])
    d = rot(conj(bolt), X[..., 24:27] + rot(X[..., 27:31], c) - fixed[None, :, 7:10]) - [0, 0, 0.012] - c
    half = 0.5 * np.radians(241.4635507296404)
    flip = mul(np.array([0, 0, np.sin(half), np.cos(half)]), np.array([0, 1.0, 0, 0]))
    ang = lambda q: 2 * np.arctan2(np.linalg.norm(q[..., :3], axis=-1), np.abs(q[..., 3]))  # noqa: E731
    a = np.minimum(ang(rel), ang(mul(rel, conj(np.broadcast_to(flip, rel.shape)))))
    axis = rot(rel, np.array([0, 0, 1.0]))[..., 2]
    return a, np.linalg.norm(d[..., :2], axis=-1), d[..., 2], axis


out = {}
for name, X in (("source", S), ("port", P)):
    a, xy, h, axis = progress(X)
    good = (a < 0.025) & (xy < 0.0025) & (np.abs(h) < 0.001)
    good[0] = False
    won = good.any(0)
    out[name] = (won, np.where(won, good.argmax(0), steps), h, xy, axis, X)
    print(f"{name}: success {won.mean():.3f}, steps to it {np.percentile(out[name][1][won], (10, 50, 90))}")
ws, wp = out["source"][0], out["port"][0]
print("both", (ws & wp).sum(), "source only", (ws & ~wp).sum(), "port only", (~ws & wp).sum(), "neither", (~ws & ~wp).sum())
print("success by the start's height above the goal [mm]")
h0 = 1000 * out["source"][2][0]
for lo, hi in ((-2, 2), (2, 5), (5, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 15), (15, 25), (25, 60)):
    k = (h0 >= lo) & (h0 < hi)
    if k.sum():
        print(f"   {lo:3d}..{hi:3d}: {k.sum():4d} starts, source {ws[k].mean():.2f}, port {wp[k].mean():.2f}")
for name in out:
    won, when, h, xy, axis, X = out[name]
    lost = ~won
    end = 1000 * h[-1, lost]
    on = 1000 * xy[-1, lost] < 3
    print(f"{name}: {lost.sum()} lost; {on.sum()} still about the bolt, heights {np.percentile(end[on], (10, 25, 50, 75, 90)) if on.any() else ''}; "
          f"off it {(~on).sum()}; heights at 20/40/80 steps median {np.median(1000 * h[[20, 40, 80]][:, :], 1)}")

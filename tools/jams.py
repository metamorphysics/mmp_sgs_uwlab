"""How often the nut jumps its thread and wedges, in the source and in the port: numpy only.
    python3 tools/jams.py episodes.npz played.bin

Wedged: at least 1.5 mm below the bolt's end, about its axis, and tilted by more than 5 degrees."""
import sys

import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=200)
z = np.load(sys.argv[1])
S, fixed, alive = z["state"], z["fixed"], z["alive"]
steps, n = alive.shape
P = np.concatenate((S[:1], np.fromfile(sys.argv[2], np.float32).reshape(steps, n, 37)))


def pose(X):
    q, r = X[..., 27:31], 1000 * (X[..., 24:27] - fixed[None, :, 7:10])
    a = 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)
    c = r + 19.156 * np.stack((2 * (q[..., 0] * q[..., 2] + q[..., 1] * q[..., 3]), 2 * (q[..., 1] * q[..., 2] - q[..., 0] * q[..., 3]), a), -1)
    return c[..., 2] - 31.156, np.hypot(c[..., 0], c[..., 1]), np.degrees(np.arccos(np.clip(np.abs(a), 0, 1)))


for name, X in (("source", S), ("port", P)):
    left, side, tilt = pose(X)
    won = ((np.abs(left) < 1) & (side < 2.5) & (tilt < 1.43)).astype(int)
    going = np.cumsum(won, 0) == 0
    if name == "source":
        going[1:] &= alive
    on = going & (left < 7.5) & (left > -2) & (side < 2)
    wedged = on & (tilt > 5)
    w = wedged.any(0)
    out = np.array([(~wedged[np.flatnonzero(wedged[:, k])[0]:, k] & going[np.flatnonzero(wedged[:, k])[0]:, k]).any() or won[:, k].any() for k in np.flatnonzero(w)])
    print(f"{name}: of {n} episodes {on.any(0).sum()} are on the thread, {w.sum()} wedge there, {out.sum()} of those come free again; "
          f"steps on the thread {on.sum()}, wedged {wedged.sum()}; tilt on it (50 90 99 99.9%) {np.percentile(tilt[on], (50, 90, 99, 99.9))}")

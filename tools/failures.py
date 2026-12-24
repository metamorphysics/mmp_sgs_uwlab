"""How failed episodes go, step by step: numpy only.
    build/replay episodes.bin played.bin policy.net; python3 tools/failures.py episodes.npz played.bin [how many]

Per step: the nut's height left [mm], its distance from the bolt's axis [mm], its tilt [deg], how far it is turned [turns],
the finger joint [rad], wrist joint 3 [rad]."""
import sys

import numpy as np

np.set_printoptions(precision=1, suppress=True, linewidth=230)
z = np.load(sys.argv[1])
S, fixed = z["state"], z["fixed"]
steps, n = z["alive"].shape
P = np.concatenate((S[:1], np.fromfile(sys.argv[2], np.float32).reshape(steps, n, 37)))
q, bolt = P[..., 27:31], fixed[None, :, 7:14]
axis = 1 - 2 * (q[..., 0] ** 2 + q[..., 1] ** 2)
over = axis[0] < 0
r = 1000 * (P[..., 24:27] - bolt[..., :3])
middle = 19.156 * np.stack((2 * (q[..., 0] * q[..., 2] + q[..., 1] * q[..., 3]), 2 * (q[..., 1] * q[..., 2] - q[..., 0] * q[..., 3]), axis), -1)
c = r + middle
left, side, tilt = c[..., 2] - 12 - 19.156, np.hypot(c[..., 0], c[..., 1]), np.degrees(np.arccos(np.clip(np.abs(axis), 0, 1)))
yaw = 2 * np.arctan2(np.where(over, q[..., 1], q[..., 2]), np.where(over, q[..., 0], q[..., 3]))
turn = np.unwrap(np.nan_to_num(yaw), axis=0) / (2 * np.pi)
won = ((np.abs(left) < 1) & (side < 2.5) & (tilt < 1.4)).any(0)
print(f"{won.mean():.3f} get the nut down (height, side and tilt only); steps on the way: ")
on = (left < 9.3) & (side < 1.5) & (tilt < 8)
lost = ~won
print("failed", lost.sum(), "| of these were on the thread at some time", (on & lost).any(0).sum(), "| lowest height left [mm]",
      np.percentile(np.where(on, left, 99).min(0)[lost & on.any(0)], (10, 25, 50, 75, 90)) if (on & lost).any() else "")
for w in np.flatnonzero(lost)[:int(sys.argv[3]) if len(sys.argv) > 3 else 6]:
    print(f"episode {w}, {'turned over' if over[w] else 'upright'}")
    k = np.arange(0, steps + 1, 8)
    for name, v in (("left", left), ("side", side), ("tilt", tilt), ("turn", turn - turn[0]), ("finger", P[..., 6]), ("wrist", P[..., 5])):
        print(f"  {name:6s}", v[k, w])

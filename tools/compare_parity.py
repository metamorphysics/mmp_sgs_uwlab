"""The port's rollouts (data/port.bin, from build/parity) against the source environment's (data/parity.npz): numpy only."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
z = np.load(ROOT / "data/parity.npz")
f = open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/port.bin", "rb")
n, steps, rollouts = np.fromfile(f, np.int32, 3)
keys = [f"{a}_{g}" for g in "0g" for a in ("zero", "grip", "random")]
family = np.arange(n) % 3
np.set_printoptions(precision=2, suppress=True, linewidth=180)


def tilt(q):  # the nut's axis
    x, y, z_, w = np.moveaxis(q, -1, 0)
    return np.stack((2 * (x * z_ + w * y), 2 * (y * z_ - w * x), 1 - 2 * (x * x + y * y)), -1)


for k in keys[:rollouts]:
    a, b = z[k + "/tick"], np.fromfile(f, np.float32, (steps * 10 + 1) * n * 37).reshape(-1, n, 37)
    if not np.isfinite(b).all():
        print(k, "NOT FINITE in worlds", np.unique(np.nonzero(~np.isfinite(b))[1]))
    print(f"--- {k}")
    e = np.abs(a - b)
    for t in (10, 60, 240):
        nut = 1000 * np.linalg.norm(a[t, :, 24:27] - b[t, :, 24:27], axis=1)
        print(f"  t {t / 100:4.1f} s: arm off by {1000 * np.median(e[t, :, :6].max(1)):6.2f} mrad median, "
              f"{1000 * e[t, :, :6].max():6.1f} most; finger {1000 * np.median(e[t, :, 6]):5.1f} median; nut, by family, "
              + ", ".join(f"{np.median(nut[family == i]):6.2f}" for i in range(3)) + " mm median, "
              + ", ".join(f"{np.percentile(nut[family == i], 80):6.1f}" for i in range(3)) + " 80%")
    for name, x in (("source", a), ("port", b)):
        moved = 1000 * np.linalg.norm(x[-1, :, 24:27] - x[0, :, 24:27], axis=1)
        lean = np.degrees(np.arccos(np.clip((tilt(x[-1, :, 27:31]) * tilt(x[0, :, 27:31])).sum(-1), -1, 1)))
        print(f"  {name:6s}: finger at the end", np.array([np.median(x[-1, family == i, 6]) for i in range(3)]),
              "nut moved [mm]", np.array([np.median(moved[family == i]) for i in range(3)]),
              "tilted [deg]", np.array([np.median(lean[family == i]) for i in range(3)]),
              "arm moved [mrad]", 1000 * np.median(np.abs(x[-1, :, :6] - x[0, :, :6]).max(1)),
              "top speeds", np.abs(x[:, :, 12:19]).max((0, 1)), "nut speed", np.abs(x[:, :, 31:34]).max())

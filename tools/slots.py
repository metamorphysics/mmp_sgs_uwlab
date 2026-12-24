"""Where the policy succeeds: a run's --slots file against the reset bank's geometry, by family. numpy only.
python3 tools/slots.py runs/eval/slots.bin [data/bridge_bank.bin]"""
import sys
import numpy as np
f = open("data/reset_bank.bin", "rb"); n = np.fromfile(f, np.int32, 2)[0]; b = np.fromfile(f, np.float32).reshape(n, -1)
if len(sys.argv) > 2:
    f = open(sys.argv[2], "rb"); m = np.fromfile(f, np.int32, 2)[0]; b = np.concatenate([b, np.fromfile(f, np.float32).reshape(m, -1)]); n += m
c = np.fromfile(sys.argv[1], np.int32).reshape(n, 2)
def rot(q, v):
    x, w = q[:, :3], q[:, 3:]; t = 2 * np.cross(x, v); return v + w * t + np.cross(x, t)
con = lambda q: np.concatenate([-q[:, :3], q[:, 3:]], 1)
up = np.tile([0, 0, 1.0], (n, 1))
r = 1e3 * rot(con(b[:, 29:33]), b[:, 12:15] - b[:, 26:29]); z = rot(b[:, 15:19], up); cos = (z * rot(b[:, 29:33], up)).sum(1)
over = cos < 0  # upside down: its origin is at the other end
tilt = np.degrees(np.arccos(np.clip(np.abs(cos), -1, 1))); side = np.hypot(r[:, 0], r[:, 1])
def table(name, m, x, edges):
    print(name)
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = m & (x >= lo) & (x < hi)
        if k.sum():
            e = c[k, 0].sum(); print(f"  {lo:6.1f} .. {hi:6.1f}: {k.sum():6d} states, {e:7d} episodes, {100 * np.minimum(c[k, 1], 100).sum() / max(np.minimum(c[k, 0], 100).sum(), 1):6.2f}%")
fam = b[:, 33]
table("assembled, upright: height [mm]", (fam == 1) & ~over, r[:, 2], np.r_[10:36:2.0])
table("assembled, turned over: height [mm]", (fam == 1) & over, r[:, 2], np.r_[44:68:2.0])
for o, name in ((False, "upright"), (True, "turned over")):
    m = (fam == 2) & (over == o)
    table(f"grasped, {name}: beside the bolt's axis [mm]", m, side, [0, 1, 2, 3, 4, 6, 8, 10, 14, 20, 40])
    table(f"grasped, {name}: tilt [deg]", m, tilt, [0, 1, 2, 3, 5, 8, 12, 20, 40, 90])
    table(f"grasped, {name}: height [mm]", m, r[:, 2], np.r_[36:100:6.0])
up = np.where(over, r[:, 2] - 38.4, r[:, 2]); away = np.hypot(side, np.maximum(up - 22.3, 0))
if (fam == 3).any():
    table("bridge: from the bolt's end [mm]", fam == 3, away, np.r_[0:36:4.0])
    table("bridge: tilt [deg]", fam == 3, tilt, [0, 1, 2, 3, 5, 8, 12, 20, 40, 90])
print("by family:", *(f"{100 * np.minimum(c[fam == k, 1], 100).sum() / max(np.minimum(c[fam == k, 0], 100).sum(), 1):.2f}%" for k in range(4)))

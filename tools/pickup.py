"""Pick-ups: success by the hand's distance from the nut, its pose and the gripper, from a --slots file.
python3 tools/pickup.py runs/eval/s.bin data/train_bank.bin"""
import re
import sys
import numpy as np
src = open("generated/robot.h").read()
arr = lambda name: np.array([float(x) for x in re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", re.search(r"\b" + name + r"\[\d+\]\s*=\s*\{(.*?)\};", src, re.S).group(1))])
T, R, F = arr("kJointTranslation").reshape(-1, 3), arr("kJointRotation").reshape(-1, 4), arr("kFingertipPosition")
Fq = arr("kFingertipRotation")
def rot(q, v): t = 2 * np.cross(q[:, :3], v); return v + q[:, 3:] * t + np.cross(q[:, :3], t)
def mul(a, b): return np.concatenate([a[:, 3:] * b[:, :3] + b[:, 3:] * a[:, :3] + np.cross(a[:, :3], b[:, :3]), a[:, 3:] * b[:, 3:] - (a[:, :3] * b[:, :3]).sum(1, keepdims=True)], 1)
f = open(sys.argv[2], "rb"); n = np.fromfile(f, np.int32, 2)[0]; b = np.fromfile(f, np.float32).reshape(n, -1).astype(float)
c = np.fromfile(sys.argv[1], np.int32).reshape(n, 2); w, e = np.minimum(c[:, 1], 100), np.minimum(c[:, 0], 100)
t = lambda v: np.tile(v, (n, 1)); p, r = np.zeros((n, 3)), t([0, 0, 0, 1.0])
for i in range(6):
    p += rot(r, t(T[i + 1])); r = mul(mul(r, t(R[i + 1])), np.stack([0 * b[:, i], 0 * b[:, i], np.sin(b[:, i] / 2), np.cos(b[:, i] / 2)], 1))
hand, down = p + rot(r, t(F)), rot(mul(r, t(Fq)), t([1.0, 0, 0]))
nut = b[:, 12:15] + rot(b[:, 15:19], t([0, 0, 0.019156])); axis = rot(b[:, 15:19], t([0, 0, 1.0]))
d = 1e3 * np.linalg.norm(nut - hand, axis=1); d3 = 1e3 * (hand - nut); side = 1e3 * np.hypot(*(nut - b[:, 26:29])[:, :2].T); tilt = np.degrees(np.arccos(np.clip(np.abs(axis[:, 2]), 0, 1)))
lean = np.degrees(np.arccos(np.clip(-down[:, 2], -1, 1)))
fam, fing = b[:, 33], b[:, 6]; off = side > 3; held = (d < 16) & (fing > 0.5)
def table(name, m, x, edges):
    print(name)
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = m & (x >= lo) & (x < hi)
        if e[k].sum(): print(f"  {lo:6.1f} .. {hi:6.1f}: {k.sum():6d} states, {e[k].sum():6d} episodes, {100 * w[k].sum() / e[k].sum():6.2f}%")
for k, name in ((3, "demonstrations"), (2, "start grasped, fallen"), (0, "grasped in the air, fallen")):
    m = (fam == k) & off & ~held
    if not e[m].sum(): continue
    print("==", name, f"not in the grip: {100 * w[m].sum() / e[m].sum():.1f}%; in it or on the axis: {100 * w[(fam == k) & ~m].sum() / max(e[(fam == k) & ~m].sum(), 1):.1f}%")
    table("hand to nut [mm]", m, d, [0, 10, 20, 30, 45, 60, 80, 120, 200, 400, 800])
    table("nut's tilt [deg]", m, tilt, [0, 10, 30, 62, 80, 90.1])
    table("hand's lean [deg]", m, lean, [0, 5, 15, 30, 60, 180])
    table("finger joint", m, fing, [0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.9])
    table("nut beside the bolt [mm]", m, side, [3, 18, 25, 40, 80, 200, 400, 1500])

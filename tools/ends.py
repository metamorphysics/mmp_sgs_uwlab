"""How a policy's episodes ended: a run's --ends file, by where they started. numpy only.
python3 tools/ends.py runs/eval/ends.bin [data/bridge_bank.bin]"""
import sys
import numpy as np
f = open("data/reset_bank.bin", "rb"); n = np.fromfile(f, np.int32, 2)[0]; b = np.fromfile(f, np.float32).reshape(n, -1)
if len(sys.argv) > 2:
    f = open(sys.argv[2], "rb"); m = np.fromfile(f, np.int32, 2)[0]; b = np.concatenate([b, np.fromfile(f, np.float32).reshape(m, -1)])
f = open(sys.argv[1], "rb"); n, k = np.fromfile(f, np.int32, 2); what = np.fromfile(f, np.int32, 3 * n).reshape(n, 3); s = np.fromfile(f, np.float32).reshape(n, k)
def rot(q, v):
    x, w = q[:, :3], q[:, 3:]; t = 2 * np.cross(x, v); return v + w * t + np.cross(x, t)
con = lambda q: np.concatenate([-q[:, :3], q[:, 3:]], 1)
def where(nutP, nutQ, boltP, boltQ):
    up = np.tile([0, 0, 1.0], (len(nutP), 1)); r = 1e3 * rot(con(boltQ), nutP - boltP); c = (rot(nutQ, up) * rot(boltQ, up)).sum(1)
    return np.where(c < 0, r[:, 2] - 38.4, r[:, 2]), np.hypot(r[:, 0], r[:, 1]), np.degrees(np.arccos(np.clip(np.abs(c), -1, 1)))
row = b[what[:, 0]]; h0, s0, t0 = where(row[:, 12:15], row[:, 15:19], row[:, 26:29], row[:, 29:33])
h1, s1, t1 = where(s[:, 24:27], s[:, 27:31], s[:, 44:47], s[:, 47:51])
fam, played, won = row[:, 33], what[:, 1] > 0, what[:, 2] > 0
def table(name, m):
    m = m & played; print(f"{name}: {m.sum()} episodes, {100 * won[m].mean():.1f}% succeed; the others end")
    f = m & ~won
    for t, k in (("on the thread, by height left [mm]", (s1 < 2) & (h1 < 22.3)), ("on the bolt's end", (s1 < 2) & (h1 >= 22.3) & (h1 < 24)), ("above it or beside, off the board", ((s1 >= 2) | (h1 >= 24)) & (h1 > 5)), ("on the board or below", (h1 <= 5))):
        e = f & k; q = np.percentile(h1[e] - 12, [10, 25, 50, 75, 90]).round(1) if e.any() else ""
        print(f"   {100 * e.sum() / max(f.sum(), 1):5.1f}%  {t} {q if 'thread' in t else ''}")
    print("   nut turned about the bolt until the end, wrist joint 3 [rad]: from", np.percentile(row[f, 5], [10, 50, 90]).round(2), "to", np.percentile(s[f, 5], [10, 50, 90]).round(2), "| finger", np.percentile(s[f, 6], [10, 50, 90]).round(2), "| tilt", np.percentile(t1[f], [10, 50, 90]).round(1))
table("assembled, on the thread", (fam == 1) & (h0 < 22)); table("assembled, above the thread", (fam == 1) & (h0 >= 22)); table("start grasped", fam == 2); table("grasped in the air", fam == 0)
if (fam == 3).any(): table("bridge", fam == 3)

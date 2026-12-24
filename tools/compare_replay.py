"""One policy step of the port against the source's, from the source's own states: numpy only.
    python3 tools/compare_replay.py episodes.npz replayed.bin"""
import sys
from collections import Counter

import numpy as np

z = np.load(sys.argv[1])
S, alive = z["state"], z["alive"]
steps, n = alive.shape
P = np.fromfile(sys.argv[2], np.float32).reshape(steps, n, 37)
labels = np.load(__file__.replace("tools/compare_replay.py", "data/parity.npz"))["shape_label"]
g2s = z["geom_to_shape"]
g2s = g2s if g2s.ndim == 1 else g2s[0]


def name(g):
    s = int(g2s[g]) - 1 if g < len(g2s) else -1  # (shape 0 is the ground)
    if s < 0:
        return "ground"
    l = str(labels[s]) if s < len(labels) else str(s)
    return l.replace("/collisions", "").replace("Robot/", "").replace("factory_", "").split("/node")[0]


t = z["touch"]
ok = alive[t[:, 0], t[:, 1]]
t = t[ok]
pair = np.sort(t[:, 2:4], 1)
key = pair[:, 0] * 1000 + pair[:, 1]
won = (z["success"] & alive).any(0)
print("alive steps", alive.sum(), "success", won.mean())
rows = Counter()
where, deep = {}, {}
for k in np.unique(key):
    sel = key == k
    m = np.zeros((steps, n), bool)
    m[t[sel, 0], t[sel, 1]] = True
    where[k], deep[k] = m, t[sel, 4].min() / 1000
    rows[k] = m.sum()


def turn(a, b):  # rotation vector size between quaternions xyzw
    return 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))


arm = 1000 * np.abs(P[..., :6] - S[1:, :, :6]).max(-1)
fin = 1000 * np.abs(P[..., 6] - S[1:, :, 6])
nut = 1000 * np.linalg.norm(P[..., 24:27] - S[1:, :, 24:27], axis=-1)
rot = np.degrees(turn(P[..., 27:31], S[1:, :, 27:31]))


def line(label, m):
    m = m & alive
    if m.sum() == 0:
        return
    q = lambda x: " ".join(f"{v:8.3f}" for v in np.percentile(x[m], (50, 90, 99)))
    print(f"{label:62s} {m.sum():6d} {100 * m[:, won].sum() / max(1, alive[:, won].sum()):5.1f}% won {100 * m[:, ~won].sum() / max(1, alive[:, ~won].sum()):5.1f}% lost | arm mrad {q(arm)} | finger {q(fin)} | nut mm {q(nut)} | nut deg {q(rot)}")


print("percentiles 50 90 99")
line("all", np.ones_like(alive))
modeled = np.zeros_like(alive)
other = np.zeros_like(alive)
for k, c in rows.most_common(40):
    a, b = name(k // 1000), name(k % 1000)
    line(f"{a} ~ {b} (deepest {deep[k]:.2f} mm)", where[k])

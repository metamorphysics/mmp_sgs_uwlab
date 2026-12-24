"""One policy step of the port against the source's, grouped by what the robot and the nut touch: numpy only.

    python3 tools/compare_replay_groups.py episodes.npz replayed.bin

Shapes (MuJoCo's numbering in the source): 0 ground, 1-16 robot, 34 nut, 35 bolt."""
import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=220)
z = np.load(sys.argv[1])
S, alive, t = z["state"], z["alive"].copy(), z["touch"]
steps, n = alive.shape
P = np.fromfile(sys.argv[2], np.float32).reshape(steps, n, 37)
alive &= np.isfinite(P).all(-1) & np.isfinite(S[1:]).all(-1) & np.isfinite(S[:-1]).all(-1)
E = 1000 * (P - S[1:])
arm, finger, nut = np.abs(E[..., :6]).max(-1), np.abs(E[..., 6]), np.linalg.norm(E[..., 24:27], axis=-1)
g = t[:, 2:4]


def touching(rows):
    """Whether such a contact penetrates at the end of the step, and at its start."""
    after = np.zeros((steps, n), bool)
    after[t[rows, 0], t[rows, 1]] = True
    before = np.zeros_like(after)
    before[1:] = after[:-1]
    return after, before


def show(name, m):
    m = m & alive
    if m.sum() < 5:
        return
    q = (50, 75, 90, 99)
    print(f"{name:32s} {m.sum():6d}  arm [mrad]", np.percentile(arm[m], q), " finger [mrad]", np.percentile(finger[m], q),
          " nut [mm]", np.percentile(nut[m], q))


robot = ((g >= 1) & (g <= 16)).any(1)
nutRow, boltRow = (g == 34).any(1), (g == 35).any(1)
rob, robBefore = touching(robot)
robBefore[0] = True
onNut, onNutBefore = touching(robot & nutRow)
thread, _ = touching(nutRow & boltRow)
other, otherBefore = touching(robot & ~nutRow)
print("percentiles 50 75 90 99")
show("all", alive)
show("robot free before and after", ~rob & ~robBefore)
show("fingers on the nut throughout", onNut & onNutBefore)
show("fingers reach the nut", onNut & ~onNutBefore)
show("fingers leave the nut", ~onNut & onNutBefore)
show("nut on the bolt, robot free", thread & ~rob & ~robBefore)
show("robot on something else", other | otherBefore)

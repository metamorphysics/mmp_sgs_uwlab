"""Does a closed gripper keep its nut? The source (reference/record_policy.py hold) against the port from the same starts
(build/replay hold.bin played.bin -).   python3 tools/compare_hold.py hold.npz played.bin"""
import sys
import numpy as np
z = np.load(sys.argv[1]); s = z["state"]; T, n = s.shape[0] - 1, s.shape[1]
p = np.concatenate([s[:1], np.fromfile(sys.argv[2], np.float32).reshape(T, n, 37)])
fell = lambda x: 1e3 * (x[0, :, 26] - x[:, :, 26])
moved = lambda x: 1e3 * np.linalg.norm(x[:, :, 24:27] - x[:1, :, 24:27], axis=2)
print("step: the nut has fallen by more than 10 mm [%] source, port; both, same; median way [mm]; finger median; nut speed [mm/s] 50/90%")
for t in (1, 2, 3, 5, 8, 12, 20, T):
    a, b = fell(s)[t] > 10, fell(p)[t] > 10; v = [1e3 * np.linalg.norm(x[t, :, 31:34], axis=1) for x in (s, p)]
    print(f"{t:3d}: {100 * a.mean():5.1f} {100 * b.mean():5.1f}; {100 * (a & b).mean():5.1f} {100 * (a == b).mean():5.1f}; {np.median(moved(s)[t]):7.2f} {np.median(moved(p)[t]):7.2f}; {np.median(s[t, :, 6]):.3f} {np.median(p[t, :, 6]):.3f}; "
          + " ".join(f"{np.percentile(x, 50):.1f}/{np.percentile(x, 90):.1f}" for x in v))

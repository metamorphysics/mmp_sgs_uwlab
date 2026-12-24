"""Reference: data/parity.npz as the port's structs (src/task.cuh) -> data/parity.bin, for build/parity.

int32 worlds, policy steps, rollouts; then per rollout: WorldParams rows, WorldState rows, actions (steps, worlds, 7), the
recorded ticks (10 steps + 1, worlds, 37), observations (steps + 1, worlds, 25), point clouds (steps + 1, worlds, 1152),
metrics (steps, worlds, 6)."""
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
z = np.load(ROOT / "data/parity.npz")
nominal = pickle.load(open(ROOT / "data/source_model.pkl", "rb"))["arrays"]["mj/body_mass"][1:18]
GROUPS = [[0], [1], [2], [3], [4], [5], [6, 7, 16], [8, 9], [10], [11], [12], [13], [14, 15]]
base = np.array([0] * 17, float)
mass, mu, state, n = z["mass"], z["mu"], z["state"], len(z["slots"])
true = np.array([4.0, 3.7, 8.393, 2.275, 1.219, 1.219, 0.1879, 0.63989, 0.00853, 0.03918, 0.02731, 0.01976, 0.02731, 0.01976,
                 0.00853, 0.03918, 1e-6])  # the source's masses before randomization (generated/robot.h's)
scale = np.stack([mass[:, g].sum(1) / true[g].sum() for g in GROUPS], 1)
keys = [f"{a}_{g}" for g in "0g" for a in ("zero", "grip", "random")]
steps = z["actions"].shape[0]
with open(ROOT / "data/parity.bin", "wb") as f:
    np.array([n, steps, len(keys)], np.int32).tofile(f)
    for k in keys:
        g = np.full((n, 1), 0.0 if k.endswith("0") else 9.81)
        params = np.concatenate((z[k + "/armature"][:, :6], z[k + "/friction"][:, :6], z[k + "/damping"][:, :6],
                                 z[k + "/kp"][:, [0, 3]], z[k + "/kd"][:, [0, 3]], z[k + "/target_ke"][:, 6:7],
                                 z[k + "/target_kd"][:, 6:7], g, scale, mass[:, 20:21], mu[:, [33, 34, 32, 17]]), 1)
        t = z[k + "/tick"]
        s = np.concatenate((t[0, :, :24], t[0, :, 24:37], state[:, 37:44], state[:, 63:70]), 1)
        a = z["actions"].copy()
        if not k.startswith("random"):
            a[:] = 0
            if k.startswith("grip"):
                a[..., 6] = -1
        for x in (params, s, a, t, z[k + "/obs"], z[k + "/pc"], z[k + "/metrics"]):
            x.astype(np.float32).tofile(f)
        print(k, params.shape, s.shape, a.shape, t.shape)
print("mass scales", scale.min(0).round(2), scale.max(0).round(2))

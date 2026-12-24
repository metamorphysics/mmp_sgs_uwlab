"""Reference: the source's reset bank (a torch file) as plain floats -> data/reset_bank.bin, for the port, which has no torch.

    python reference/export_bank.py UWLab/logs/nist/rank_0/reset_bank.pt     (written there by the source's own training)

int32 rows, floats per row; then per row: 12 joint positions, nut pose 7, board pose 7, bolt pose 7 (position, quaternion
xyzw, relative to the environment's origin), family (0 grasp_asset_in_air, 1 start_assembled, 2 start_grasped)."""
import sys
from pathlib import Path

import numpy as np
import torch

b = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
d, tags = b["data"].numpy(), b["tags"].numpy()
# the source's layout: robot root 13, 12 positions, 12 velocities, then 13 each: nut, board, bolt
i = 37
nut, board, bolt = (d[:, i + 13 * k:i + 13 * k + 13] for k in range(3))
if abs(np.median(board[:, 2]) + 0.013) > 1e-3:      # (the scene's own order: board first)
    board, nut = nut, board
assert np.allclose(board[:, 2], -0.013, atol=1e-3) and np.allclose(bolt[:, 2], -0.013 + 0.005492, atol=1e-3)
for x in (d[:, 7:13], d[:, 25:37], nut[:, 7:], board[:, 7:], bolt[:, 7:]):
    assert np.abs(x).max() == 0, "the bank's states are at rest"
rows = np.concatenate((d[:, 13:25], nut[:, :7], board[:, :7], bolt[:, :7], tags[:, None].astype(np.float32)), 1).astype(np.float32)
out = Path(__file__).resolve().parent.parent / "data/reset_bank.bin"
with open(out, "wb") as f:
    np.array(rows.shape, np.int32).tofile(f)
    rows.tofile(f)
print(rows.shape, out, np.bincount(tags), "gripper joints follow the finger:",
      np.abs(rows[:, 7:12] - rows[:, 6:7] * np.array([1, 1, -1, 1, 1])).max())

"""Open the UNMODIFIED UW Lab nut-threading environment, without Isaac Sim's Kit: Newton needs none.

Reference only: audits, parity recordings and the final evaluation. Nothing in the port imports this. Needs the python of
an installed UW Lab (https://github.com/UW-Lab/UWLab) and its folder in the environment variable UWLAB_ROOT."""
import argparse
import contextlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
if not (Path(os.environ.get("UWLAB_ROOT", "")) / "source/uwlab_tasks").is_dir():
    sys.exit("UWLAB_ROOT must name the folder of UW Lab (https://github.com/UW-Lab/UWLab)")
TASK = "UW-Nut-Thread-Ur7e-v0"
BANK = Path(__file__).resolve().parent.parent / "data/reset_bank.pt"


def make_bank():
    """The start states the source collected, from data/reset_bank.bin back into the source's own format (see export_bank.py)."""
    import torch
    with open(BANK.with_suffix(".bin"), "rb") as f:
        n, k = np.fromfile(f, np.int32, 2)
        b = np.fromfile(f, np.float32).reshape(n, k)
    d = np.zeros((n, 76), np.float32)
    d[:, 5:7] = 4.4703484e-08, 1        # the robot's root, as the source has it
    d[:, 13:25] = b[:, :12]             # joint positions; everything is at rest
    for column, pose in ((37, b[:, 19:26]), (50, b[:, 12:19]), (63, b[:, 26:33])):  # board, nut, bolt
        d[:, column:column + 7] = pose
    names = ["grasp_asset_in_air", "start_assembled", "start_grasped"]
    torch.save(dict(data=torch.from_numpy(d), tags=torch.from_numpy(b[:, 33].astype(np.int64)), size=int(n), state_dim=76, tag_names=names), BANK)


@contextlib.contextmanager
def source_env(num_envs, bank=BANK, buffer_size=32768, seed=42, edit=None, device="cuda:0"):
    if Path(bank) == BANK and not BANK.exists():
        make_bank()
    from isaaclab.app import launch_simulation
    args = argparse.Namespace(device=device, headless=True, enable_cameras=False, livestream=-1, visualizer=None)
    from isaaclab_tasks.utils import parse_env_cfg
    import gymnasium as gym
    import uwlab_tasks  # noqa: F401
    from uwlab_tasks.manager_based.manipulation.nist.utils.training import size_collision_buffers
    cfg = parse_env_cfg(TASK, device=device, num_envs=num_envs)
    cfg.seed = seed
    size_collision_buffers(cfg)
    params = cfg.events.reset_positioning.params
    params["buffer_size"] = buffer_size
    params["precollect_load_path"] = str(bank)
    cfg.physics_evidence_dir = tempfile.mkdtemp(prefix="nut_thread_")
    if edit:
        edit(cfg)
    with launch_simulation(cfg, args):
        assert "isaacsim" not in sys.modules or not hasattr(sys.modules["isaacsim"], "SimulationApp"), "Kit was loaded"
        env = gym.make(TASK, cfg=cfg)
        try:
            yield env
        finally:
            env.close()

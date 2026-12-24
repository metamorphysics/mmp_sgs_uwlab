"""Reference: the last wrist joint driven into its limit in the UNMODIFIED source environment, tick by tick.
python reference/record_limit.py out.npz"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_env import source_env  # noqa: E402

with source_env(16) as env:
    import torch
    import warp as wp
    u, T = env.unwrapped, wp.to_torch
    env.reset()
    robot, dev, n = u.scene["robot"], u.device, u.num_envs
    backend = u.sim.backend_manager.backend
    solver = next(getattr(backend, k) for k in ("solver", "_solver") if hasattr(backend, k))
    d, m = solver.mjw_data, solver.mjw_model
    print("solver", {k: (getattr(m.opt, k).numpy() if hasattr(getattr(m.opt, k), "numpy") else getattr(m.opt, k)) for k in
                     ("iterations", "ls_iterations", "tolerance", "ls_tolerance", "integrator", "cone", "disableflags", "enableflags", "timestep")})
    for k in ("jnt_solref", "jnt_solimp", "jnt_range", "dof_invweight0", "jnt_margin", "jnt_limited"):
        if hasattr(m, k):
            v = getattr(m, k).numpy()
            print(k, v.shape, v.reshape(v.shape[0], -1, *v.shape[2:])[0][:7] if v.ndim > 1 else v[:7])
    u._reset_idx = lambda *_a, **_k: None
    # the wrist near its limit, the rest where it is; the nut far off
    q = T(robot.data.joint_pos).clone(); q[:, 5] = 6.0
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    nut = u.scene["rod"]; pose = T(nut.data.root_pose_w).clone(); pose[:, 0] += 3.0
    nut.write_root_pose_to_sim(pose)
    rec = []
    term = u.action_manager._terms["arm"]
    old = u.action_manager.apply_action
    def apply():
        old()
        rec.append(torch.cat((T(robot.data.joint_pos)[:, :7], T(robot.data.joint_vel)[:, :7], T(robot.data.applied_torque)[:, :7] if hasattr(robot.data, "applied_torque") else q[:, :7] * 0,
                              T(d.qpos)[:, :7], T(d.qvel)[:, :7]), 1).cpu().numpy().copy())
    u.action_manager.apply_action = apply
    act = torch.zeros((n, 7), device=dev); act[:, 5] = -9.0; act[:, 6] = 1
    with torch.inference_mode():
        for k in range(12):
            env.step(act)
    r = np.stack(rec)
    np.savez(sys.argv[1], rec=r)
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print("tick: angle past the limit, speed, torque; the solver's own")
    for t in range(0, len(r), 2):
        print("LIMIT", t, r[t, 0, 5] - 2 * np.pi, r[t, 0, 12], r[t, 0, 19], r[t, 0, 26] - 2 * np.pi, r[t, 0, 33])

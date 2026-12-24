"""Reference: the contacts the UNMODIFIED source environment solves -> data/contacts.npz.

    python reference/record_contacts.py [--envs 96]

The worlds start in the parity test's states (data/parity.npz) at full gravity with the gripper closing; after 1, 5, 20
and 100 ticks of 10 ms every contact in MuJoCo-Warp's buffer is saved: world, shapes, distance, point, normal, friction,
solver constants. The specialized kernel's contacts are designed and checked against these."""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_env import BANK, source_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=96)
a = p.parse_args()
parity = np.load(HERE.parent / "data/parity.npz")

with source_env(a.envs) as env:
    import torch
    import warp as wp
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events as ev
    u = env.unwrapped
    T = wp.to_torch
    env.reset()
    n, dev = u.num_envs, u.device
    params = u.event_manager.get_term_cfg("reset_positioning").params
    bank = torch.load(BANK, map_location=dev, weights_only=False)
    ids = torch.arange(n, device=dev)
    slots = torch.as_tensor(parity["slots"][:n], device=dev)
    robot, nut, bolt = (u.scene[k] for k in ("robot", "rod", "bolt"))
    backend = u.sim.backend_manager.backend
    phys = u.cfg.sim.physics
    print("substeps", phys.num_substeps, "collision_decimation", phys.collision_decimation, "impratio", phys.solver_cfg.impratio,
          "decimation", u.cfg.decimation, "dt", u.cfg.sim.dt)
    solver = next(getattr(backend, k) for k in ("solver", "_solver") if hasattr(backend, k))
    d, mj = solver.mjw_data, solver.mjw_model
    out = dict(collision_decimation=phys.collision_decimation, substeps=phys.num_substeps, slots=slots.cpu().numpy(),
               labels=np.array([str(x).replace("/World/envs/env_0/", "") for x in backend.model.shape_label if "env_0" in str(x) or "ground" in str(x)]))
    print("contact fields", [k for k in dir(d.contact) if not k.startswith("_")][:40])
    u.reset(seed=11)
    ev_g = u.event_manager.get_term_cfg("variable_gravity")
    ev_g.params["gravity_distribution_params"] = ((0.0, 0.0, -9.81), (0.0, 0.0, -9.81))
    ev_g.func(u, ids, **ev_g.params)
    ev.set_reset_state(u, bank["data"][slots].clone(), ids, params["reset_assets"], is_relative=True)
    for t in u.action_manager._terms.values():
        t.reset(ids)
    u.scene.write_data_to_sim()
    u.sim.forward()
    u.scene.update(0.0)
    u._reset_idx = lambda *_a, **_k: None
    update, ticks = u.scene.update, [0]

    def hook(dt):
        update(dt)
        ticks[0] += 1
        t = ticks[0]
        if t not in (1, 5, 20, 100):
            return
        k = int(d.nacon.numpy()[0])
        c = d.contact
        for name in ("worldid", "geom", "dist", "pos", "frame", "friction", "solref", "solimp", "dim", "includemargin"):
            out[f"{t}/{name}"] = getattr(c, name).numpy()[:k]
        for name in ("nefc", "solver_niter"):
            out[f"{t}/{name}"] = getattr(d, name).numpy()
        for name in ("qpos", "qvel", "qacc", "qacc_smooth", "qfrc_smooth", "qfrc_constraint", "qfrc_passive", "qfrc_actuator",
                     "qfrc_bias", "qfrc_applied", "ctrl", "nf", "ne", "nl"):
            if hasattr(d, name):
                out[f"{t}/{name}"] = getattr(d, name).numpy()
        rows = min(int(d.nefc.numpy().max()), 400)
        for name in ("type", "id", "pos", "D", "vel", "aref", "force", "frictionloss"):
            if hasattr(d.efc, name):
                out[f"{t}/efc_{name}"] = getattr(d.efc, name).numpy()[:, :rows]
        if t == 1:  # the live model: what the resets and the startup randomization have made of the compiled one
            for name in ("dof_armature", "dof_frictionloss", "dof_damping", "dof_invweight0", "dof_solref", "dof_solimp", "body_mass",
                         "body_inertia", "body_invweight0", "jnt_range", "jnt_solref", "jnt_solimp", "eq_solref", "eq_solimp",
                         "actuator_gainprm", "actuator_biasprm", "jnt_actfrcrange", "body_gravcomp"):
                out[f"model/{name}"] = getattr(mj, name).numpy()
            out["model/timestep"], out["model/gravity"] = mj.opt.timestep.numpy(), mj.opt.gravity.numpy()
        out[f"{t}/state"] = torch.cat((T(robot.data.joint_pos), T(robot.data.joint_vel), T(nut.data.root_pos_w), T(nut.data.root_quat_w),
                                       T(nut.data.root_lin_vel_w), T(nut.data.root_ang_vel_w), T(bolt.data.root_pos_w),
                                       T(bolt.data.root_quat_w)), 1).cpu().numpy()
        print("tick", t, "contacts", k, "rows a world", d.nefc.numpy().mean(), "Newton steps", d.solver_niter.numpy().mean(), flush=True)

    u.scene.update = hook
    act = torch.zeros((n, 7), device=dev)
    act[:, 6] = -1.0
    for _ in range(10):
        u.step(act)
    out["origins"] = u.scene.env_origins.cpu().numpy()
    np.savez_compressed(HERE.parent / "data/contacts.npz", **out)
    print("saved", len(out))

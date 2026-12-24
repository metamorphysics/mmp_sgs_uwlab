"""Reference: rollouts of the UNMODIFIED source environment for the port's parity tests -> data/parity.npz.

    python reference/record_parity.py [--envs 96] [--steps 24]

Every world starts from a known state of the reset bank (32 of each family). Three rollouts from the same start:
    zero     zero actions (the arm holds, the gripper closes: the source maps a gripper action >= 0 to open, < 0 to close)
    grip     zero arm actions, gripper commanded closed
    random   seeded random actions, a third of the size of a fresh policy's, gripper closed
each with gravity off and with full gravity. Recorded per 10 ms tick: joints, the nut, the wrist; per policy step: the
observation, rewards, terminations and the task's metrics. The worlds' randomized parameters go with them, so the port
runs with the same ones."""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_env import BANK, source_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=96)
p.add_argument("--steps", type=int, default=24)
a = p.parse_args()

with source_env(a.envs) as env:
    import torch
    import warp as wp
    u = env.unwrapped
    T = wp.to_torch
    env.reset()
    n, dev = u.num_envs, u.device
    acc = u.event_manager.get_term_cfg("reset_positioning").func
    params = u.event_manager.get_term_cfg("reset_positioning").params
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events as ev
    bank = torch.load(BANK, map_location=dev, weights_only=False)
    ids = torch.arange(n, device=dev)
    g = torch.Generator(device="cpu").manual_seed(7)
    slots = torch.empty(n, dtype=torch.long, device=dev)
    for f in range(3):
        rows = (bank["tags"] == f).nonzero().flatten().cpu()
        mine = ids[ids % 3 == f]
        slots[mine] = rows[torch.randperm(len(rows), generator=g)[:len(mine)]].to(dev)
    robot, nut, bolt, board = (u.scene[k] for k in ("robot", "rod", "bolt", "nistboard"))
    backend = u.sim.backend_manager.backend
    arm = u.action_manager._terms["arm"]
    origins = u.scene.env_origins
    act = torch.randn((a.steps, n, 7), generator=g).to(dev) / 3
    act[..., 6] = -1.0
    out = dict(slots=slots.cpu().numpy(), tags=bank["tags"][slots].cpu().numpy(), actions=act.cpu().numpy(),
               state=bank["data"][slots].cpu().numpy(), origins=origins.cpu().numpy())
    m = backend.model
    nb, ns = len(m.body_mass) // n, None
    sw = m.shape_world.numpy()
    out["mass"] = m.body_mass.numpy().reshape(n, nb)
    out["inertia"] = m.body_inertia.numpy().reshape(n, nb, 3, 3)
    out["com"] = m.body_com.numpy().reshape(n, nb, 3)
    out["mu"] = np.stack([m.shape_material_mu.numpy()[sw == w] for w in range(n)])
    out["shape_label"] = np.array([str(x).replace("/World/envs/env_0/", "") for x, w in zip(m.shape_label, sw) if w == 0])
    nd = len(m.joint_armature) // n

    def set_gravity(gz):
        # the solver's own per-world gravity, as the source's reset event writes it
        ev_g = u.event_manager.get_term_cfg("variable_gravity")
        ev_g.params["gravity_distribution_params"] = ((0.0, 0.0, gz), (0.0, 0.0, gz))
        ev_g.func(u, ids, **ev_g.params)

    def tick():
        return torch.cat((T(robot.data.joint_pos), T(robot.data.joint_vel), T(nut.data.root_pos_w) - origins,
                          T(nut.data.root_quat_w), T(nut.data.root_lin_vel_w), T(nut.data.root_ang_vel_w)), 1).clone()

    real_step = u.sim.step
    ticks = []

    def step(*args, **kw):
        r = real_step(*args, **kw)
        ticks.append(None)
        return r

    for gz in (0.0, -9.81):
        for name in ("zero", "grip", "random"):
            u.reset(seed=11)
            set_gravity(gz)
            ev.set_reset_state(u, bank["data"][slots].clone(), ids, params["reset_assets"], is_relative=True)
            for t in u.action_manager._terms.values():
                t.reset(ids)
            u.action_manager.reset(ids)
            u.episode_length_buf[:] = 0
            u.scene.write_data_to_sim()
            u.sim.forward()
            u.scene.update(0.0)
            key = f"{name}_{'g' if gz else '0'}"
            tr = {k: [] for k in ("tick", "obs", "pc", "rew", "done", "metrics", "ee")}
            tr["tick"].append(tick())
            for k in ("armature", "friction", "damping", "target_ke", "target_kd"):
                out[f"{key}/{k}"] = getattr(m, "joint_" + k).numpy().reshape(n, nd)[:, :12].copy()
            out[f"{key}/kp"], out[f"{key}/kd"] = arm._kp.cpu().numpy(), arm._kd.cpu().numpy()
            o = u.observation_manager.compute()
            tr["obs"].append(o["proprio"].clone())
            tr["pc"].append(o["pointcloud"].clone())
            alive = torch.ones(n, dtype=torch.bool, device=dev)
            update = u.scene.update
            rows = []

            def hook(dt, _u=update, _r=rows):
                _u(dt)
                _r.append(tick())

            u.scene.update = hook
            # no automatic resets: an ended world runs on, and `done` says from when to ignore it
            reset_idx = u._reset_idx
            u._reset_idx = lambda *_a, **_k: None
            for t in range(a.steps):
                action = act[t] if name == "random" else torch.zeros_like(act[t])
                if name == "grip":
                    action[:, 6] = -1.0
                obs, rew, term, trunc, _ = u.step(action)
                pc = u.termination_manager.get_term_cfg("progress_context").func
                tr["obs"].append(obs["proprio"].clone())
                tr["pc"].append(obs["pointcloud"].clone())
                tr["rew"].append(rew.clone())
                tr["done"].append((term | trunc).clone())
                tr["metrics"].append(torch.stack((pc.orient_err, pc.xy_distance, pc.z_distance, pc.is_success.float(),
                                                  u.termination_manager.get_term("abnormal").float(),
                                                  u.termination_manager.get_term("rod_oob").float()), 1).clone())
            u.scene.update = update
            u._reset_idx = reset_idx
            tr["tick"] += rows
            for k, v in tr.items():
                if v:
                    out[f"{key}/{k}"] = torch.stack(v).cpu().numpy()
            q = out[f"{key}/tick"]
            print(key, "ticks", q.shape, "finite", np.isfinite(q).all(), "ended", int(torch.stack(tr["done"]).any(0).sum()),
                  "nut moved [mm] median", round(1000 * float(np.nanmedian(np.linalg.norm(q[-1, :, 24:27] - q[0, :, 24:27], axis=1))), 2),
                  flush=True)
    np.savez_compressed(HERE.parent / "data/parity.npz", **out)
    print("saved", len(out), "arrays")

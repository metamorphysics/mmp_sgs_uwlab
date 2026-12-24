"""Reference: a policy's episodes in the UNMODIFIED source environment, for one-step comparisons with the port
-> an .npz, and next to it the .bin that build/replay reads.

    python reference/record_policy.py policy.npz out.npz [--envs 512] [--family 1] [--gravity 9.81] [--steps 160]

policy.npz can be the word hold: the gripper closed, the arm told to stay.

Per policy step: the whole state, the action, whether the episode still runs, and which shapes touch (penetrate)."""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy import Policy  # noqa: E402
from source_env import BANK, source_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("policy")
p.add_argument("out")
p.add_argument("--envs", type=int, default=512)
p.add_argument("--family", type=int, default=1)
p.add_argument("--gravity", type=float, default=9.81)
p.add_argument("--seed", type=int, default=5)
p.add_argument("--steps", type=int, default=0)
a = p.parse_args()
GROUPS = [[0], [1], [2], [3], [4], [5], [6, 7, 16], [8, 9], [10], [11], [12], [13], [14, 15]]
TRUE = np.array([4.0, 3.7, 8.393, 2.275, 1.219, 1.219, 0.1879, 0.63989, 0.00853, 0.03918, 0.02731, 0.01976, 0.02731, 0.01976,
                 0.00853, 0.03918, 1e-6])

with source_env(a.envs) as env:
    import torch
    import warp as wp
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events as ev
    u, T = env.unwrapped, wp.to_torch
    env.reset()
    n, dev = u.num_envs, u.device
    policy = Policy(a.policy, dev) if a.policy != "hold" else lambda *_: torch.tensor([[0, 0, 0, 0, 0, 0, -1.0]], device=dev).repeat(n, 1)
    params = u.event_manager.get_term_cfg("reset_positioning").params
    bank = torch.load(BANK, map_location=dev, weights_only=False)
    ids = torch.arange(n, device=dev)
    rows = (bank["tags"] == a.family).nonzero().flatten().cpu()
    slots = rows[torch.randperm(len(rows), generator=torch.Generator(device="cpu").manual_seed(a.seed))[:n]].to(dev)
    robot, nut = u.scene["robot"], u.scene["rod"]
    backend = u.sim.backend_manager.backend
    solver = next(getattr(backend, k) for k in ("solver", "_solver") if hasattr(backend, k))
    d, m, arm, origins = solver.mjw_data, backend.model, u.action_manager._terms["arm"], u.scene.env_origins
    g = u.event_manager.get_term_cfg("variable_gravity")
    g.params["gravity_distribution_params"] = ((0.0, 0.0, -a.gravity), (0.0, 0.0, -a.gravity))
    g.func(u, ids, **g.params)
    ev.set_reset_state(u, bank["data"][slots].clone(), ids, params["reset_assets"], is_relative=True)
    u.action_manager.reset(ids)
    u.episode_length_buf[:] = 0
    u.scene.write_data_to_sim()
    u.sim.forward()
    u.scene.update(0.0)
    o = u.observation_manager.compute()
    u._reset_idx = lambda *_a, **_k: None

    def state():
        return torch.cat((T(robot.data.joint_pos), T(robot.data.joint_vel), T(nut.data.root_pos_w) - origins,
                          T(nut.data.root_quat_w), T(nut.data.root_lin_vel_w), T(nut.data.root_ang_vel_w)), 1).clone()

    out = dict(slots=slots.cpu().numpy(), origins=origins.cpu().numpy())
    rec = {k: [] for k in ("state", "action", "alive", "success", "metrics")}
    touch = []
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    rec["state"].append(state())
    pc = u.termination_manager.get_term_cfg("progress_context").func
    with torch.inference_mode():
        last = a.steps or u.max_episode_length
        for step in range(last):
            act = policy(o["proprio"], o["pointcloud"])
            rec["action"].append(act.clone())
            rec["alive"].append(alive.clone())
            o, _, term, trunc, _ = u.step(act)
            rec["state"].append(state())
            rec["success"].append(pc.is_success.clone())
            rec["metrics"].append(torch.stack((pc.orient_err, pc.xy_distance, pc.z_distance), 1).clone())
            alive = alive & ~(term | trunc)
            k = int(d.nacon.numpy()[0])
            c = d.contact
            dist = c.dist.numpy()[:k]
            hit = dist < 0
            if step + 1 in (1, 3, 40, 80, 120, last):  # every contact in full
                for name in ("worldid", "geom", "dist", "pos", "frame", "friction"):
                    out[f"contacts{step + 1}/{name}"] = getattr(c, name).numpy()[:k]
                first = c.efc_address.numpy()[:k]
                force = d.efc.force.numpy()
                out[f"contacts{step + 1}/force"] = np.where(first >= 0, np.take_along_axis(force[c.worldid.numpy()[:k]], np.maximum(first, 0), 1), 0)
            touch.append(np.concatenate((np.full((hit.sum(), 1), step), c.worldid.numpy()[:k][hit][:, None], c.geom.numpy()[:k][hit],
                                         (1e6 * dist[hit])[:, None]), 1).astype(np.int32))
    out.update({k: torch.stack(v).cpu().numpy() for k, v in rec.items()})
    out["touch"] = np.concatenate(touch)
    out["geom_to_shape"] = solver.mjc_geom_to_newton_shape.numpy() if hasattr(solver, "mjc_geom_to_newton_shape") else np.zeros(0)
    sw, nd = m.shape_world.numpy(), len(m.joint_armature) // n
    mass = m.body_mass.numpy().reshape(n, -1)
    mu = np.stack([m.shape_material_mu.numpy()[sw == w] for w in range(n)])
    j = {k: getattr(m, "joint_" + k).numpy().reshape(n, nd) for k in ("armature", "friction", "damping", "target_ke", "target_kd")}
    kp, kd = arm._kp.cpu().numpy(), arm._kd.cpu().numpy()
    scale = np.stack([mass[:, g_].sum(1) / TRUE[g_].sum() for g_ in GROUPS], 1)
    out["params"] = np.concatenate((j["armature"][:, :6], j["friction"][:, :6], j["damping"][:, :6], kp[:, [0, 3]], kd[:, [0, 3]],
                                    j["target_ke"][:, 6:7], j["target_kd"][:, 6:7], np.full((n, 1), a.gravity), scale, mass[:, 20:21],
                                    mu[:, [33, 34, 32, 17]]), 1).astype(np.float32)
    s = bank["data"][slots].cpu().numpy()
    out["fixed"] = np.concatenate((s[:, 37:44], s[:, 63:70]), 1).astype(np.float32)
np.savez_compressed(a.out, **out)
with open(Path(a.out).with_suffix(".bin"), "wb") as f:
    np.array([n, len(rec["action"])], np.int32).tofile(f)
    for k in ("params", "fixed", "state", "action"):
        out[k].astype(np.float32).tofile(f)
won = (out["success"] & out["alive"]).any(0)
print(f"RESULT {n} episodes, success {won.mean():.3f}; touching rows {len(out['touch'])}")

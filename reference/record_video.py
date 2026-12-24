"""A policy's episodes in the UNMODIFIED source environment, every 10 ms, with the scene's meshes, for tools/render_video.py.

    python reference/record_video.py policy.npz out.npz [--envs 256] [--seed 3] [--keep 12]

Starts are drawn evenly from the source's bank, full gravity, mean actions. Keeps the successful episodes that began in the
air and shows them in the order of how calmly the hand moved; prints each one's length."""
import argparse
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
p.add_argument("--envs", type=int, default=256)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--keep", type=int, default=12)
p.add_argument("--family", type=int, default=0)
a = p.parse_args()

with source_env(a.envs, seed=a.seed) as env:
    import newton
    import torch
    import warp as wp
    u = env.unwrapped
    env.reset()
    n, dev = u.num_envs, u.device
    policy = Policy(a.policy, dev)
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events as ev
    params = u.event_manager.get_term_cfg("reset_positioning").params
    bank = torch.load(BANK, map_location=dev, weights_only=False)
    ids = torch.arange(n, device=dev)
    rows = (bank["tags"] == a.family).nonzero().flatten().cpu()
    slots = rows[torch.randperm(len(rows), generator=torch.Generator(device="cpu").manual_seed(a.seed))[:n]].to(dev)
    g = u.event_manager.get_term_cfg("variable_gravity")
    g.params["gravity_distribution_params"] = ((0.0, 0.0, -9.81), (0.0, 0.0, -9.81))
    g.func(u, ids, **g.params)
    ev.set_reset_state(u, bank["data"][slots].clone(), ids, params["reset_assets"], is_relative=True)
    u.action_manager.reset(ids)
    u.episode_length_buf[:] = 0
    u.scene.write_data_to_sim()
    u.sim.forward()
    u.scene.update(0.0)
    o = u.observation_manager.compute()
    u._reset_idx = lambda *_a, **_k: None  # an ended world runs on
    backend = u.sim.backend_manager.backend
    m = backend.model
    state = next(getattr(backend, k) for k in ("state_0", "_state_0") if hasattr(backend, k))
    bw = m.body_world.numpy()
    per = int((bw == 0).sum())
    first = np.array([np.flatnonzero(bw == w)[0] for w in range(n)])
    index = torch.as_tensor(first[:, None] + np.arange(per)[None], device=dev)
    poses, update = [], u.scene.update

    def grab(*args, **kw):
        update(*args, **kw)
        poses.append(wp.to_torch(state.body_q)[index].cpu().numpy())
    poses.append(wp.to_torch(state.body_q)[index].cpu().numpy())
    u.scene.update = grab
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    won, length, rough = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    before = None
    with torch.inference_mode():
        for step in range(u.max_episode_length):
            act = policy(o["proprio"], o["pointcloud"])
            if before is not None:
                rough += alive * (act - before)[:, :6].square().sum(1)
            before = act.clone()
            o, _, term, trunc, _ = u.step(act)
            now = alive & (term | trunc)
            won |= now & u.termination_manager.get_term_cfg("progress_context").func.is_success
            length += alive
            alive &= ~now
    q = np.stack(poses)  # (ticks + 1, worlds, bodies, 7)
    origins = u.scene.env_origins.cpu().numpy()
    length, won, rough = length.cpu().numpy(), won.cpu().numpy(), (rough / length).cpu().numpy()
    order = [w for w in np.argsort(rough) if won[w]][:a.keep]
    print(f"RESULT {n} episodes, {won.sum()} successful, {len(q)} poses each")
    out = dict(origins=origins[order], length=length[order], rough=rough[order], pose=np.stack([q[:, w] for w in order]))
    names = [k.split("/")[-1] for k in m.body_label[first[0]:first[0] + per]]
    out["bodies"] = np.array(names)
    #	the shapes of world 0 and the common ones; each kept world has its own copy of the fixed ones
    sw, sb, sf, st = m.shape_world.numpy(), m.shape_body.numpy(), m.shape_flags.numpy(), m.shape_type.numpy()
    tf, sc = m.shape_transform.numpy(), m.shape_scale.numpy()
    color = m.shape_color.numpy() if m.shape_color is not None else np.full((len(sw), 3), 0.6)
    info = []
    per_shape = int((sw == 0).sum())
    s0 = np.flatnonzero(sw == 0)
    for k, s in enumerate(np.concatenate((s0, np.flatnonzero(sw < 0)))):
        src, kind = m.shape_source[s], newton.GeoType(int(st[s])).name
        body = int(sb[s])
        info.append((m.shape_label[s], kind, body - first[0] if body >= 0 else -1, int(sf[s]), int(sw[s])))
        out[f"tf{k}"], out[f"sc{k}"], out[f"color{k}"] = tf[s], sc[s], color[s]
        if body < 0 and sw[s] == 0:  # fixed in the world: where each kept world has it
            out[f"at{k}"] = np.stack([tf[np.flatnonzero(sw == w)[k]] for w in order])
        if src is not None and hasattr(src, "vertices"):
            out[f"v{k}"], out[f"f{k}"] = np.asarray(src.vertices, np.float32), np.asarray(src.indices, np.int32)
    out["shapes"] = np.array([list(map(str, i)) for i in info])
np.savez_compressed(a.out, **out)
for i in info:
    print(i)
for w, l, r in zip(order, out["length"], out["rough"]):
    print(f"world {w}: {l:.0f} steps, change of action {r:.3f}")

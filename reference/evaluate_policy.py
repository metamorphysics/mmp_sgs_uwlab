"""The acceptance test: a policy trained in the port, in the UNMODIFIED source environment.

    python reference/evaluate_policy.py policy.npz [--envs 1024] [--seed 1] [--noise 1: actions drawn as in training]
    python reference/evaluate_policy.py model.pt ... : a checkpoint of the source's own training

(policy.npz: tools/export_policy.py.) One episode a world at full gravity, from reset states drawn evenly from the
source's own bank, mean actions (or with the training's noise, as the source's own training log counts), the environment's own observations, randomization, terminations and success test. An
ended world's later steps do not count."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy import Expert, Policy  # noqa: E402
from source_env import BANK, source_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("policy")
p.add_argument("--envs", type=int, default=1024)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--gravity", type=float, default=9.81)
p.add_argument("--noise", type=int, default=0)
a = p.parse_args()
FAMILY = ("grasp_asset_in_air", "start_assembled", "start_grasped")


with source_env(a.envs, seed=a.seed) as env:
    import torch
    u = env.unwrapped
    own = a.policy.endswith(".pt")
    policy = None if own else Policy(a.policy, u.device, a.noise, a.seed)
    env.reset()
    n, dev = u.num_envs, u.device
    from uwlab_tasks.manager_based.manipulation.nist.mdp import events as ev
    params = u.event_manager.get_term_cfg("reset_positioning").params
    bank = torch.load(BANK, map_location=dev, weights_only=False)
    ids = torch.arange(n, device=dev)
    slots = torch.randint(len(bank["tags"]), (n,), generator=torch.Generator(device="cpu").manual_seed(a.seed)).to(dev)
    family = bank["tags"][slots]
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
    if own:
        policy = Expert(a.policy, u.device, (o["proprio"], o["pointcloud"]), a.noise, a.seed)
    u._reset_idx = lambda *_a, **_k: None  # an ended world runs on, uncounted
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    won, length = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, device=dev)
    ended = {k: 0 for k in u.termination_manager.active_terms}
    with torch.inference_mode():
        for step in range(u.max_episode_length + 1):
            o, _, term, trunc, _ = u.step(policy(o["proprio"], o["pointcloud"]))
            now = alive & (term | trunc)
            for k in ended:
                ended[k] += int((now & u.termination_manager.get_term(k)).sum())
            won |= now & u.termination_manager.get_term_cfg("progress_context").func.is_success
            length += alive
            alive &= ~now
            if not alive.any():
                break
    if own:
        sha, iteration = hashlib.sha256(Path(a.policy).read_bytes()).hexdigest(), int(torch.load(a.policy, map_location="cpu", weights_only=True)["iter"])
    else:
        sha, iteration = str(np.load(a.policy)["checkpoint_sha256"]), int(np.load(a.policy)["iteration"])
    out = dict(policy=str(a.policy), checkpoint_sha256=sha, iteration=iteration,
               episodes=n, gravity=a.gravity, seed=a.seed, noise=a.noise, success=float(won.float().mean()), unfinished=int(alive.sum()), ended_by=ended,
               by_family={FAMILY[f]: [int(won[family == f].sum()), int((family == f).sum())] for f in range(3)},
               mean_length=float(length.mean()))
    print("RESULT", json.dumps(out), flush=True)
    path = Path(a.policy).with_suffix(f".source_seed{a.seed}{'_noise' if a.noise else ''}.json")
    path.write_text(json.dumps(out, indent=1) + "\n")

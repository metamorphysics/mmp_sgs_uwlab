"""A policy of the port (tools/export_policy.py) on the source environment's own observations. Torch: reference only."""
import numpy as np

MIDDLE, ENTRY = 0.019155951216816902, 0.0223


def derived(xp, nut, bolt, fine=True):
    """What the port's policy sees besides the frames (src/task.cuh, observe), from them. xp: numpy or torch."""
    N, B = nut.reshape(-1, 4, 3), bolt.reshape(-1, 4, 3)       # rows: the frame's x, y, z axes, its position
    in_bolt = lambda v: xp.einsum("nij,nj->ni", B[:, :3], v)  # noqa: E731
    out = [100 * in_bolt(N[:, 3] - B[:, 3]), in_bolt(N[:, 2]), in_bolt(N[:, 0])[:, :2]]
    if fine:
        soft = lambda x, s: x / (s + abs(x))  # noqa: E731
        hand = N[:, 3] + MIDDLE * N[:, 2]
        over = in_bolt(hand - B[:, 3])
        over = xp.stack((over[:, 0], over[:, 1], over[:, 2] - MIDDLE - ENTRY), 1)
        a, b = N[:, 0, 1], N[:, 1, 1]
        size = (a * a + b * b) ** 0.5
        k = 1 / xp.clip(size, 1e-3, None)
        c, s = k * a, k * b
        c, s = c * c - s * s, 2 * c * s
        turns = xp.stack((size * (4 * c**3 - 3 * c), N[:, 2, 0] * (3 * s - 4 * s**3)), 1)
        out += [soft(hand, 0.004), soft(hand, 0.04), soft(over, 0.002), soft(over, 0.03), turns]
    return xp.concatenate(out, 1)


def t_generator(torch, device, seed):
    g = torch.Generator(device=device)
    g.manual_seed(seed + 1000)
    return g


class Expert:
    """A checkpoint of the source's own training, in the source's own network class."""

    def __init__(self, path, device, obs, noise=False, seed=0):
        import torch
        from tensordict import TensorDict
        from uwlab_rl.rsl_rl.encoder_model import MLPEncoderModel
        from uwlab_tasks.manager_based.manipulation.nist.agents.rsl_rl_ppo_cfg import NISTSim2RealPPORunnerCfg
        cfg, self.t = NISTSim2RealPPORunnerCfg(), torch
        actor = cfg.actor.to_dict()
        actor.pop("class_name")
        actor = {k: v for k, v in actor.items() if k in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg", "encoder_cfg")}
        self.wrap = lambda p, c: TensorDict({"proprio": p, "pointcloud": c}, batch_size=[len(p)])
        self.net = MLPEncoderModel(self.wrap(*obs), cfg.obs_groups, "actor", 7, **actor).to(device)
        self.net.load_state_dict(torch.load(path, map_location=device, weights_only=True)["actor_state_dict"])  # (strict)
        self.net.eval()
        self.noise = noise
        torch.manual_seed(seed)

    def __call__(self, proprio, cloud):
        return self.net(self.wrap(proprio, cloud), stochastic_output=bool(self.noise))


class Policy:
    """The source's observation -> the mean action; with noise, one drawn as in training (its log std is the network's)."""

    def __init__(self, path, device, noise=False, seed=0):
        import torch
        self.t = torch
        self.p = {k: torch.as_tensor(v, device=device) for k, v in np.load(path).items() if v.dtype.kind in "fi"}
        self.n = int(self.p["layers"])
        self.limits = [float(x) for x in self.p["std_limits"]] if "std_limits" in self.p else [0.05, 10.0]
        self.noise = t_generator(torch, device, seed) if noise else None

    def __call__(self, proprio, cloud):
        t, p = self.t, self.p
        nut, bolt = cloud[:, 384:768] @ p["nut_frame"].T, cloud[:, 768:1152] @ p["bolt_frame"].T
        x = t.cat((proprio, nut, bolt, derived(t, nut, bolt, fine=len(p["mean"]) > 64)), 1)
        x = t.nn.functional.pad(x, (0, len(p["mean"]) - x.shape[1]))
        x = ((x - p["mean"]) / (p["std"] + 0.01)).clamp(-float(p["clip"]), float(p["clip"]))
        for k in range(self.n):
            x = x @ p[f"w{k}"] + p[f"b{k}"]
            if k + 1 < self.n:
                x = t.nn.functional.elu(x)
        if self.noise is None:
            return x[:, :7]
        half = x.shape[1] // 2  # (a row: 7 means, a zero, 7 logarithms, a zero)
        return x[:, :7] + x[:, half:half + 7].exp().clamp(*self.limits) * t.randn(x[:, :7].shape, device=x.device, generator=self.noise)

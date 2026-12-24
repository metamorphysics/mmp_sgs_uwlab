"""A checkpoint of build/train as a policy for the source environment: its observation in, its action out. Numpy only.

    python3 tools/export_policy.py runs/x/008000.ckpt policy.npz [--check dump.bin]

The source's policy sees 25 proprioceptive numbers and 1,152 of point clouds (the gripper's, the nut's, the bolt's 128
points in the fingertips' frame). The port's sees the nut's and the bolt's frames instead. A cloud is its frame times
fixed points, so the frame is a fixed matrix (`frames`, 12 x 384) times the cloud; the rest of the port's input follows
from the two frames. The file holds everything Policy below needs; reference/evaluate_policy.py runs it.

--check: compare with what the trainer itself did (build/train --evaluate 1 --checkpoint x --dump dump.bin)."""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from policy import derived  # noqa: E402
PROPRIO, POINTS, ACTIONS = 25, 128, 7


def read(path):
    raw = Path(path).read_bytes()
    assert raw[:8] == b"NUTPPO01", "not a checkpoint of build/train"
    at, out = 8, {}
    for name, t in (("hidden", np.int32), ("dims", np.int32), ("layout", np.int64), ("params", np.float32),
                    ("norm", np.float32), ("m", np.float32), ("v", np.float32)):
        n = int(np.frombuffer(raw, np.int64, 1, at)[0])
        out[name] = np.frombuffer(raw, t, n, at + 8)
        at += 8 + n * np.dtype(t).itemsize
    out["count"] = float(np.frombuffer(raw, np.float64, 1, at)[0])
    out["iteration"] = int(np.frombuffer(raw, np.int32, 1, at + 16)[0])
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    return out


def scene_points(name):
    text = (ROOT / "generated/robot.h").read_text()
    body = re.search(r"\b" + name + r"\[\d+\] = \{([^}]*)\}", text).group(1)
    return np.array([float(x.rstrip("f")) for x in body.replace("\n", "").split(",") if x]).reshape(-1, 3)


def frame_matrix(points):
    """12 x 384: a cloud (points in order, x y z each) -> the frame's columns and its position."""
    A = np.concatenate((points, np.ones((len(points), 1))), 1)
    return np.kron(np.linalg.pinv(A), np.eye(3))


def policy_arrays(c, clip):
    O, hidden, layers = int(c["dims"][0]), c["hidden"], len(c["hidden"]) + 1
    AO = int(c["dims"][9])
    out = dict(mean=c["norm"][:O], std=c["norm"][2 * O:3 * O], clip=np.float32(clip), layers=np.int32(layers),
               nut_frame=frame_matrix(scene_points("kNutPoints")).astype(np.float32),
               bolt_frame=frame_matrix(scene_points("kBoltPoints")).astype(np.float32),
               iteration=np.int32(c["iteration"]), checkpoint_sha256=np.array(c["sha256"]))
    size = O
    for k in range(layers):
        to = int(hidden[k]) if k + 1 < layers else AO
        w, b = int(c["layout"][2 * k]), int(c["layout"][2 * k + 1])
        out[f"w{k}"] = c["params"][w:w + size * to].reshape(size, to)
        out[f"b{k}"] = c["params"][b:b + to]
        size = to
    return out


def run(p, x):
    """The mean action from the port's own observation rows."""
    x = np.clip((x - p["mean"]) / (p["std"] + 0.01), -p["clip"], p["clip"])
    n = int(p["layers"])
    for k in range(n):
        x = x @ p[f"w{k}"] + p[f"b{k}"]
        if k + 1 < n:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return x[:, :ACTIONS]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("checkpoint")
    a.add_argument("out")
    a.add_argument("--clip", type=float, default=10, help="the training's --obs_clip")
    a.add_argument("--check")
    a.add_argument("--raw", help="also write it for build/replay")
    a = a.parse_args()
    c = read(a.checkpoint)
    p = policy_arrays(c, a.clip)
    options = Path(a.checkpoint).with_name("options.txt")  # the limits of the training's noise
    o = dict(x.split(None, 1) for x in options.read_text().splitlines() if len(x.split()) > 1) if options.exists() else {}
    p["std_limits"] = np.array([float(o.get("--std_min", 0.05)), float(o.get("--std_max", 10))], np.float32)
    np.savez(a.out, **p)
    print(f"{a.out}: iteration {c['iteration']}, networks {list(c['hidden'])}, checkpoint sha256 {c['sha256']}")
    if a.raw:
        rows = [[int(p["layers"]), len(p["mean"]), float(p["clip"])], p["mean"], p["std"]]
        for k in range(int(p["layers"])):
            rows += [p[f"w{k}"].shape, p[f"w{k}"].ravel(), p[f"b{k}"]]
        np.concatenate([np.asarray(r, np.float32) for r in rows]).tofile(a.raw)
    if a.check:
        with open(a.check, "rb") as f:
            n, obs, act = np.fromfile(f, np.int32, 3)
            x = np.fromfile(f, np.float32, n * obs).reshape(n, obs)
            y = np.fromfile(f, np.float32, n * act).reshape(n, act)[:, :ACTIONS]
        d = derived(np, x[:, 25:37], x[:, 37:49], fine=obs > 64)
        print(f"the inputs that follow from the frames: off by {np.abs(d - x[:, 49:49 + d.shape[1]]).max():.2g} at most")
        e = np.abs(run(p, x) - y)
        print(f"against the trainer's own {n} actions: off by {e.max():.2g} at most, {np.median(e):.2g} median "
              f"(actions up to {np.abs(y).max():.2f})")

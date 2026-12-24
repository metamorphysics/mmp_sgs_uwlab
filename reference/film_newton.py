"""A policy's episode in the UNMODIFIED source environment, drawn by Newton's own viewer (OpenGL, headless): the shapes
the physics collides with, as the source has them. The fingertips are their convex hulls, the nut, the bolt and the board
the meshes their distance fields are made from (within 0.1 mm), the arm its links' hulls.

    python reference/film_newton.py policy.npz out.mp4 [--envs 32] [--seed 3] [--world -1] [--still 0.3 0.5]
    python reference/film_newton.py poses.npz out.mp4 [--episode 4]     # an episode recorded by reference/record_video.py


Run from UW Lab's folder, in its Python environment, as reference/record_video.py. Starts are drawn evenly from the
source's bank (family 0: the nut in the air), full gravity, mean actions. Without --world it films the successful
episode in which the hand moved most calmly. Given poses.npz instead, it draws that recorded episode, the one
tools/render_video.py path-traces, in one world of the source environment. 50 pictures a second, real time; a close-up of the nut in the corner,
looking across the gripper's closing axis so that no finger stands between the lens and the nut."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy import Policy  # noqa: E402
from source_env import BANK, source_env  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("source", help="policy.npz to run, or poses.npz (reference/record_video.py) to replay")
p.add_argument("out")
p.add_argument("--envs", type=int, default=32)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--family", type=int, default=0)
p.add_argument("--world", type=int, default=-1, help="the world to film; -1: the calmest successful one")
p.add_argument("--episode", type=int, default=0, help="the recorded episode to replay, with poses.npz")
p.add_argument("--width", type=int, default=1920)
p.add_argument("--height", type=int, default=1080)
p.add_argument("--follow", type=float, default=0.4, help="the close-up's turn is smoothed over this many seconds either side")
p.add_argument("--hold", type=float, default=1.5, help="seconds to stay on the last picture")
p.add_argument("--still", type=float, nargs="*", default=None, help="only these moments (0..1) of the episode, into out-<k>.png")
a = p.parse_args()


def turn(q, v):
    x, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(x, v)
    return v + w * t + np.cross(x, t)


def smooth(x, ticks):
    """A moving mean over ticks either side, along the first axis."""
    return np.stack([np.convolve(np.pad(c, ticks, "edge"), np.ones(2 * ticks + 1) / (2 * ticks + 1), "valid") for c in x.reshape(len(x), -1).T], 1).reshape(x.shape)


recorded = np.load(a.source)
replay = "pose" in recorded.files
with source_env(1 if replay else a.envs, seed=a.seed) as env:
    import newton
    import torch
    import warp as wp
    from PIL import Image
    u = env.unwrapped
    env.reset()
    n, dev = u.num_envs, u.device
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
    named = lambda world: {str(m.body_label[i]).split("/")[-1]: i for i in np.flatnonzero(bw == world)}
    if replay:
        #	the recorded world's bodies, moved from its place to world 0's
        e = a.episode
        name, shift = named(0), u.scene.env_origins[0].cpu().numpy() - recorded["origins"][e]
        Q = np.repeat(state.body_q.numpy()[None], len(recorded["pose"][e]), 0)
        for j, body in enumerate(recorded["bodies"]):
            Q[:, name[str(body)]] = recorded["pose"][e][:, j]
            Q[:, name[str(body)], :3] += shift
        w, ticks = 0, int(recorded["length"][e]) * 10
        print(f"replaying recorded episode {e}: {ticks // 10} steps")
    else:
        policy = Policy(a.source, dev)
        #	every body of every world, every tick (10 ms)
        states, update = [wp.to_torch(state.body_q).clone()], u.scene.update

        def grab(*args, **kw):
            update(*args, **kw)
            states.append(wp.to_torch(state.body_q).clone())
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
        u.scene.update = update
        Q = torch.stack(states).cpu().numpy()  # (ticks + 1, all bodies, 7)
        length, won, rough = length.cpu().numpy(), won.cpu().numpy(), (rough / length).cpu().numpy()
        print(f"RESULT {n} episodes, {won.sum()} successful")
        w = a.world if a.world >= 0 else [k for k in np.argsort(rough) if won[k]][0]
        print(f"filming world {w}: {'success' if won[w] else 'no success'} after {length[w]:.0f} steps")
        name, ticks = named(w), int(length[w]) * 10

    q = Q[:ticks + 1]
    at = lambda body, local: q[:, name[body], :3] + turn(q[:, name[body], 3:], np.array(local))
    middle = smooth(at("factory_nut_loose", [0, 0, .019]), 25)  # the nut's centre
    goal = at("factory_bolt_loose", [0, 0, .025])[0]
    axis = at("left_inner_finger", [.13, .052, 0]) - at("right_inner_finger", [.13, -.052, 0])
    #	the close-up looks across the closing axis; the axis has no front, so either side, unwrapped, starting on the side
    #	the wide camera looks from
    across = np.unwrap(2 * np.arctan2(axis[:, 1], axis[:, 0])) / 2 + np.pi / 2
    start = np.radians(202.)  # (as tools/render_video.py: its yaw 112 + 90)
    across += np.pi * np.round((start - across[0]) / np.pi)
    across = np.degrees(smooth(across, int(round(100 * a.follow))))

    #	the table frame's posts in front and its top touch nothing and would stand before the camera: left out of the
    #	picture, as tools/render_video.py does (the simulation is over; nothing steps after this)
    sb, tf, labels = m.shape_body.numpy(), m.shape_transform.numpy(), [str(x) for x in m.shape_label]
    flags, here = m.shape_flags.numpy(), u.scene.env_origins[int(w)].cpu().numpy()
    for s in np.flatnonzero(m.shape_world.numpy() == w):
        if "/Table/collisions/" in labels[s] and sb[s] >= 0:
            c = q[0, sb[s], :3] + turn(q[0, sb[s], 3:], tf[s, :3]) - here  # the box's centre, in the world's own frame
            if c[2] > 1. or (c[0] > .3 and c[2] > -.004):
                print("left out of the picture:", labels[s].split("/")[-1], np.round(c, 2))
                flags[s] = 0
    m.shape_flags.assign(flags)

    view = newton.viewer.ViewerGL(width=a.width, height=a.height, headless=True)
    view.set_model(m)
    view.set_world_offsets((0.0, 0.0, 0.0))
    view.set_visible_worlds([int(w)], reflow=False)
    view.show_ui = False
    view.show_collision = True
    #	the distance fields' surfaces would be drawn over the meshes they are made from (z-fighting): the meshes only
    view._sdf_isomesh_populated = True

    def shot(target, distance, yaw, pitch, fov):
        """A picture looking along (yaw, pitch) [deg] at target from distance [m]."""
        y, pp = np.radians(yaw), np.radians(pitch)
        front = np.array([np.cos(y) * np.cos(pp), np.sin(y) * np.cos(pp), np.sin(pp)])
        eye = np.asarray(target) - distance * front
        view.camera.fov = fov
        view.set_camera(wp.vec3(*map(float, eye)), float(pitch), float(yaw))
        view.begin_frame(0.0)
        view.log_state(state)
        view.end_frame()
        return view.get_frame().numpy()

    k = a.width * 3 // 10  # the close-up's size

    def frame(tick):
        t = min(tick, ticks)
        s = min(tick / max(ticks, 1), 1)
        ease = s * s * (3 - 2 * s)  # (the camera's way: slow at both ends)
        state.body_q.assign(Q[t])
        look = .5 * middle[t] + .5 * goal
        big = shot(look + [-.12 + .06 * ease, 0, .17 - .07 * ease], 1.75 - .5 * ease, 210 - 16 * ease, -17 - 5 * ease, 32).copy()
        close = shot(middle[t], .30, across[t], -24, 24)
        h, wd = close.shape[:2]
        close = np.asarray(Image.fromarray(close[:, (wd - h) // 2:(wd + h) // 2]).resize((k, k), Image.LANCZOS))
        mm = a.height // 36
        big[-mm - k - 3:-mm + 3, -mm - k - 3:-mm + 3] = 235
        big[-mm - k:-mm, -mm - k:-mm] = close
        return big

    if a.still is not None:
        for i, s in enumerate(a.still):
            Image.fromarray(frame(int(round(s * ticks)))).save(f"{a.out}-{i}.png")
    else:
        film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
                                 "-r", "50", "-i", "-", "-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p", a.out],
                                stdin=subprocess.PIPE)
        pictures = list(range(0, ticks + int(100 * a.hold) + 1, 2))
        for tick in pictures:
            if tick <= ticks + 1 or tick == pictures[0]:  # (then the last picture stays)
                picture = np.ascontiguousarray(frame(tick)).tobytes()
            film.stdin.write(picture)
        film.stdin.close()
        film.wait()
        print(f"{len(pictures)} pictures, {len(pictures) / 50:.1f} s: {a.out}")
    view.close()

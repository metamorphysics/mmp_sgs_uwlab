"""An episode played in the source environment as a film, by Metamorphysics' path tracer (TinyPathTracer), headless.

    python tools/render_video.py poses.npz visuals.npz out.mp4 [--episode 0] [--still 0.4 still.png] [--samples 48]

poses.npz: reference/record_video.py; visuals.npz: reference/export_visuals.py. Needs metamorphysics with its path tracer,
numpy and ffmpeg. The film runs in real time, 50 pictures a second, each the mean of --samples frames with nothing moving."""
import argparse
import subprocess

import numpy as np
from metamorphysics import pytinypathtracer as pt

p = argparse.ArgumentParser()
p.add_argument("poses")
p.add_argument("visuals")
p.add_argument("out")
p.add_argument("--episode", type=int, default=0)
p.add_argument("--device", type=int, default=0)
p.add_argument("--samples", type=int, default=48)
p.add_argument("--width", type=int, default=1920)
p.add_argument("--height", type=int, default=1080)
p.add_argument("--still", type=float, nargs="*", default=None, help="only these moments (0..1) of the episode, into out-<k>.ppm")
p.add_argument("--yaw", type=float, default=0, help="turn both cameras [deg]")
p.add_argument("--pitch", type=float, default=0)
p.add_argument("--hold", type=float, default=1.5, help="seconds to stay on the last picture")
p.add_argument("--part", type=int, nargs=2, default=(0, 1), help="part k of n of the pictures, as a film of its own")
p.add_argument("--follow", type=float, default=0, help="the close-up looks across the gripper's closing axis, smoothed over "
               "this many seconds either side (0: a fixed direction, where a finger can stand between the lens and the nut)")
p.add_argument("--hull", nargs="*", default=[], help="draw these bodies' meshes as the source collides with them: Newton's convex "
               "hull, from poses.npz. The fingertip pads' (left_inner_finger right_inner_finger) fills a recess up to 7 mm deep "
               "in the back of the pad, and the nut touches that")
a = p.parse_args()
V, Q, vec = pt.TinyVector3f, pt.TinyQuaternionf, lambda x: pt.TinyVector3f(*map(float, x))

#	what a material of the source looks like here: its colour (linear, else the source's), kind, roughness
LOOK = {"URBlue": ((.30, .50, .66), "coat", .12), "JointGrey": ((.10, .10, .105), "coat", .2), "LinkGrey": ((.62, .63, .65), "metal", .22),
        "Black": ((.02, .02, .022), "coat", .3), "Cod_Gray": ((.018, .018, .02), "coat", .18), "Pumice": ((.60, .60, .60), "metal", .25),
        "Periwinkle_Gray": ((.55, .56, .60), "metal", .22), "Silver_Rust": ((.55, .55, .56), "metal", .25), "Mystic": ((.60, .61, .62), "metal", .2),
        "Nobel": ((.06, .06, .065), "matte", 0), "vention_metal": ((.70, .71, .73), "metal", .28), "vention_mat": ((.045, .047, .053), "coat", .3),
        "metal_plate": ((.55, .55, .56), "metal", .3), "nistboard_material": ((.20, .205, .22), "coat", .16),
        "nut": ((1.0, .66, .16), "metal", .12), "bolt": ((.72, .76, .82), "metal", .12)}


def corner_normals(v, f, crease=38):
    """A normal a corner: the mean of the faces around it that turn less than `crease` degrees from its own."""
    _, same = np.unique(np.round(v / 1e-6).astype(np.int64), axis=0, return_inverse=True)
    g = same.reshape(-1)[f]
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    unit = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    corner = g.ravel()
    order = np.argsort(corner, kind="stable")
    count = np.bincount(corner, minlength=corner.max() + 1)
    start = np.concatenate(([0], np.cumsum(count)[:-1]))
    around = np.minimum(count[corner], 64)
    mine = np.repeat(np.arange(len(corner)), around)
    k = np.arange(len(mine)) - np.repeat(np.cumsum(around) - around, around)
    other = order[start[corner[mine]] + k] // 3
    keep = (unit[mine // 3] * unit[other]).sum(1) > np.cos(np.radians(crease))
    out = np.zeros((len(corner), 3))
    for j in range(3):
        out[:, j] = np.bincount(mine[keep], n[other[keep], j], len(corner))
    size = np.linalg.norm(out, axis=1, keepdims=True)
    return np.where(size > 1e-20, out / np.maximum(size, 1e-20), np.repeat(unit, 3, 0)).reshape(-1, 3, 3)


def turn(q, v):
    x, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(x, v)
    return v + w * t + np.cross(x, t)


z, e = np.load(a.visuals), np.load(a.poses)
bodies = list(e["bodies"])
pose, length, origin = e["pose"][a.episode].copy(), int(e["length"][a.episode]) * 10, e["origins"][a.episode]
pose[:, :, :3] -= origin
parts = []  # (body, triangles' corners and normals, look)
for k, row in enumerate(z["info"]):
    path, kind, body, visible, _, color, material = row[:7]
    if kind != "Mesh" or visible != "True" or body not in bodies or not any(s in path for s in ("/visuals", "/visulas", "/Nut/", "/Bolt/")):
        continue
    if path.endswith("bolt_m16"):  # (the bolt itself is a body of its own)
        continue
    v, f = z[f"v{k}"].astype(np.float64), z[f"f{k}"]
    collider = path.replace("/visuals/", "/collisions/")
    hull = next((j for j, s in enumerate(e["shapes"]) if s[0] == collider and s[1] == "CONVEX_MESH"), None) if body in a.hull else None
    if hull is not None:
        tf = e[f"tf{hull}"]
        v, f = turn(tf[3:], e[f"v{hull}"] * e[f"sc{hull}"]) + tf[:3], e[f"f{hull}"].reshape(-1, 3)
    normals = corner_normals(v, f)
    if "vention" in path:  # (the table frame's two front posts and its top would stand before the camera: left out)
        w = turn(pose[0, bodies.index(body), 3:], v) + pose[0, bodies.index(body), :3]
        c = w[f].mean(1)
        stay = ~((c[:, 2] > -.004) & (c[:, 0] > .3))
        f, normals = f[stay], normals[stay]
    own = "nut" if "/Nut/" in path else "bolt" if "/Bolt/" in path or "bolt_m" in path or "screw" in path else material.split(" ")[0]
    left = np.ones(len(f), bool)
    subsets = [s[10:] for s in z.files if s.startswith(f"subsetlook{k}_")] if hull is None else []
    if hull is not None and f"subsetlook{k}_0" in z.files:
        own = str(z[f"subsetlook{k}_0"][0])  # (a hull has no faces of the mesh's: all in its first material)
    groups = []
    for s in subsets:
        chosen = np.isin(z[f"face{k}"], z["subset" + s])  # (no subsets on the table's)
        look = z["subsetlook" + s]
        groups.append((chosen & left, str(look[0]), str(look[1])))
        left &= ~chosen
    groups.append((left, own, color))
    for chosen, name, c in groups:
        if chosen.any():
            rgb, model, rough = LOOK.get(name, (None, "coat", .25))
            if rgb is None:
                rgb = np.array([float(x) for x in c.strip("()").split(",")])
                rgb = np.where(rgb < 0, .5, rgb)
            parts.append((bodies.index(body), v[f[chosen]], normals[chosen], rgb, model, rough))


class Camera:
    def __init__(self, width, height, fov):
        self.app = pt.TinyHeadlessApp(width, height, cuda_device=a.device)
        r = self.r = self.app.renderer
        t = self.t = r.path_tracer
        self.body, self.ids = [], []
        for body, tri, nrm, rgb, model, rough in parts:
            rows = np.concatenate((tri.reshape(-1, 3), np.ones((3 * len(tri), 1)), nrm.reshape(-1, 3), np.zeros((3 * len(tri), 2))), 1).astype(np.float32)
            s = r.register_shape(rows.ravel(), np.arange(len(rows), dtype=np.int32), -1, True)
            if model == "metal":
                r.set_shape_material(s, pt.MATERIAL_METAL, rough)
            elif model == "coat":
                r.set_shape_coat(s, .045, rough, .8)
            self.ids.append(r.register_graphics_instance(s, V(0, 0, 0), Q(0, 0, 0, 1), vec(rgb), V(1, 1, 1)))
            self.body.append(body)
        #	the floor, under the table
        g, h = 12., -.885
        rows = np.array([[x, y, h, 1, 0, 0, 1, 0, 0] for x, y in ((-g, -g), (g, -g), (g, g), (-g, g))], np.float32)
        s = r.register_shape(rows.ravel(), np.array([0, 1, 2, 0, 2, 3], np.int32), -1, True)
        r.set_shape_coat(s, .04, .25, .6)
        r.register_graphics_instance(s, V(0, 0, 0), Q(0, 0, 0, 1), V(.32, .33, .35), V(1, 1, 1))
        t.scale, t.exposure, t.tonemap = 1., 1.0, pt.TONEMAP_ACES
        t.set_sky((.55, .60, .70), (.80, .82, .86), (.22, .22, .23))
        t.set_sun((.75, -.5, .8), (1.9, 1.75, 1.5), 6., 3.)  # a warm key light from the front left
        t.set_lamp((-.2, .55, 1.7), (.9, 0, 0), (0, .9, 0), (9., 9.5, 10.5), True)  # a cool softbox behind, facing down
        t.denoise, t.taa, t.converge, t.converge_after = True, True, True, 0.
        t.specular_bounces, t.firefly_clamp = 8, 8
        self.camera = pt.TinyCamera()
        self.camera.set_camera_up_axis(2)
        self.fov, self.aspect = fov, width / height

    def picture(self, q, target, distance, yaw, pitch):
        b = np.asarray(self.body)
        self.r.write_instance_transforms_to_cpu(np.asarray(self.ids, np.int32), q[b, :3].astype(np.float32), q[b, 3:].astype(np.float32))
        self.r.write_transforms()
        c = self.camera
        c.set_camera_target_position(*map(float, target))
        c.set_camera_distance(float(distance)), c.set_camera_yaw(float(yaw)), c.set_camera_pitch(float(pitch))
        self.r.set_camera(c)
        self.r.update_camera(2)
        #	the lens: vertical field of view (column-major, as OpenGL's)
        m, up = np.array(self.r.projection_matrix, np.float32).ravel(), 1 / np.tan(np.radians(self.fov) / 2)
        m[0], m[5] = up / self.aspect, up
        self.r.projection_matrix = m.tolist()
        for _ in range(a.samples):
            self.r.render_scene()
        return np.ascontiguousarray(self.t.read_pixels()[:, :, :3])


nut, bolt = bodies.index("factory_nut_loose"), bodies.index("factory_bolt_loose")


middle = pose[:, nut, :3] + turn(pose[:, nut, 3:], np.array([0, 0, .019]))  # the nut's centre
goal = pose[0, bolt, :3] + turn(pose[0, bolt, 3:], np.array([0, 0, .025]))
box = 25
smooth = np.stack([np.convolve(np.pad(middle[:, j], box, "edge"), np.ones(2 * box + 1) / (2 * box + 1), "valid") for j in range(3)], 1)
#	the close-up's direction. A camera's yaw y looks along the horizontal direction y + 90 deg, so yaw = the closing axis's
#	own direction looks across it, with one pad left and one right of the nut. The axis has no front: either side, unwrapped,
#	starting on the one nearer the fixed camera's 112 deg.
fixed = 112.
if a.follow > 0:
    pad = lambda name, y: pose[:, bodies.index(name), :3] + turn(pose[:, bodies.index(name), 3:], np.array([.13, y, 0]))
    axis = pad("left_inner_finger", .052) - pad("right_inner_finger", -.052)
    across = np.unwrap(2 * np.arctan2(axis[:, 1], axis[:, 0])) / 2
    across += np.pi * np.round((np.radians(fixed) - across[0]) / np.pi)
    w = int(round(100 * a.follow))
    across = np.degrees(np.convolve(np.pad(across, w, "edge"), np.ones(2 * w + 1) / (2 * w + 1), "valid"))
wide, close = Camera(a.width, a.height, 32), Camera(a.width * 3 // 10, a.width * 3 // 10, 24)
inset = close.t


def frame(tick, yaw=0., pitch=0.):
    s = min(tick / max(length, 1), 1)
    ease = s * s * (3 - 2 * s)  # (the camera's way: slow at both ends)
    q = pose[min(tick, length)]
    look = .5 * smooth[min(tick, length)] + .5 * goal
    big = wide.picture(q, look + [-.12 + .06 * ease, 0, .17 - .07 * ease], 1.75 - .5 * ease, 120 - 16 * ease + yaw, -17 - 5 * ease + pitch)
    small = close.picture(q, smooth[min(tick, length)], .30, (across[min(tick, length)] if a.follow > 0 else fixed - 10 * ease) + yaw, -24 + pitch)
    k, m = small.shape[0], a.height // 36
    big = big.copy()
    big[-m - k - 3:-m + 3, -m - k - 3:-m + 3] = 235
    big[-m - k:-m, -m - k:-m] = small
    return big


if a.still is not None:
    for i, s in enumerate(a.still):
        x = frame(int(round(s * length)), a.yaw, a.pitch)
        with open(f"{a.out}-{i}.ppm", "wb") as f:
            f.write(b"P6 %d %d 255\n" % (x.shape[1], x.shape[0]) + x.tobytes())
    print(wide.t.averaged_frames, "frames averaged", wide.t.last_error)
else:
    ticks = list(range(0, length + int(100 * a.hold) + 1, 2))
    n = len(ticks)
    ticks = ticks[a.part[0] * n // a.part[1]:(a.part[0] + 1) * n // a.part[1]]
    film = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}", "-r", "50", "-i", "-",
                             "-c:v", "libx264", "-crf", "12", "-preset", "medium", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    for tick in ticks:
        if tick <= length + 1 or tick == ticks[0]:  # (then the last picture stays)
            picture = frame(tick, a.yaw, a.pitch).tobytes()
        film.stdin.write(picture)
    film.stdin.close()
    film.wait()
    print(f"{len(ticks)} pictures, {len(ticks) / 50:.1f} s")

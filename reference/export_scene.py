"""Reference: the audited source model (data/source_model.pkl) as plain C++ numbers -> generated/robot.h and
generated/pieces.h.

The robot (its fixed links merged), the links' collision hulls, the nut and the bolt as convex pieces in the way of
Bullet 4's nist_nutbolt (24 wedges a turn, the thread's own dimensions measured from the source's meshes), the board, the
table, the policy's points, and the nominal joint parameters. Needs numpy and scipy (Qhull); nothing at run time does."""
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent.parent
d = pickle.load(open(ROOT / "data/source_model.pkl", "rb"))
a, task, meshes = d["arrays"], d["task"], d["meshes"]


def rot(q, v):  # q x y z w
    u, w = np.asarray(q[:3], float), float(q[3])
    v = np.asarray(v, float)
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def qmul(p, q):
    (x, y, z, w), (X, Y, Z, W) = p, q
    return np.array([w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W,
                     w * W - x * X - y * Y - z * Z])


def mat(q):
    return np.stack([rot(q, e) for e in np.eye(3)], 1)


def xyzw(q):
    q = np.array([q[1], q[2], q[3], q[0]], float)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


# --- the robot: (source bodies welded together), parent, the source body that carries the joint
GROUPS = [([0], -1), ([1], 0), ([2], 1), ([3], 2), ([4], 3), ([5], 4), ([6, 7, 16], 5), ([8, 9], 6), ([10], 6), ([11], 8),
          ([12], 6), ([13], 10), ([14, 15], 6)]
COUPLE = {8: (7, 1.0), 9: (7, 1.0), 10: (7, -1.0), 11: (7, 1.0), 12: (7, 1.0)}
bpos, bquat = a["mj/body_pos"], a["mj/body_quat"]
q0 = np.zeros(12)
jnt = {}  # robot body -> mj joint
for k, (bodies, _) in enumerate(GROUPS):
    if k:
        jnt[k] = int(a["mj/body_jntadr"][bodies[0] + 1])
anchor = {b: (a["mj/jnt_pos"][jnt[k]] if k else np.zeros(3)) for k, (bodies, _) in enumerate(GROUPS) for b in bodies[:1]}
offset = {}  # source body -> (position, rotation) in its robot body's frame (at the joint's anchor, the first body's axes)
for k, (bodies, _) in enumerate(GROUPS):
    offset[bodies[0]] = (-np.asarray(anchor[bodies[0]], float), np.array([0, 0, 0, 1.0]))
    for b in bodies[1:]:
        p = int(a["mj/body_parentid"][b + 1]) - 1
        P, Q = offset[p]
        offset[b] = (P + rot(Q, bpos[b + 1]), qmul(Q, xyzw(bquat[b + 1])))
rows = []
for k, (bodies, parent) in enumerate(GROUPS):
    b = bodies[0]
    if k == 0:
        t, q, axis = np.zeros(3), np.array([0, 0, 0, 1.0]), np.array([0, 0, 1.0])
    else:
        sp = int(a["mj/body_parentid"][b + 1]) - 1
        P, Q = offset[sp]
        q = qmul(Q, xyzw(bquat[b + 1]))
        t = P + rot(Q, bpos[b + 1]) + rot(q, anchor[b])
        axis = np.round(a["mj/jnt_axis"][jnt[k]], 6) + 0.0
        assert abs(abs(axis[2]) - 1) < 1e-6
    m, c = 0.0, np.zeros(3)
    parts = []
    for s in bodies:
        mb = float(a["mj/body_mass"][s + 1])
        P, Q = offset[s]
        com = P + rot(Q, a["mj/body_ipos"][s + 1])
        R = mat(qmul(Q, xyzw(a["mj/body_iquat"][s + 1])))
        parts.append((mb, com, R @ np.diag(a["mj/body_inertia"][s + 1]) @ R.T))
        m += mb
        c += mb * com
    c /= m
    inertia = sum(I + mb * (np.dot(x - c, x - c) * np.eye(3) - np.outer(x - c, x - c)) for mb, x, I in parts)
    rows.append(dict(parent=parent, t=t, q=q, axis=axis[2], m=m, c=c, I=inertia))
assert [jnt[k] for k in range(1, 13)] == list(range(12)), "joints in the source's order"


# --- convex pieces
def hull(v):
    v = np.asarray(v, float)
    return v[np.sort(ConvexHull(v, qhull_options="Qt Pp").vertices)]


def clip(v, z, keep):  # the part of the hull of v above (keep 1) or below (-1) z
    s = keep * (v[:, 2] - z)
    if (s >= -1e-9).all():
        return v
    if (s <= 1e-9).all():
        return None
    out = [p for p, x in zip(v, s) if x >= 0]
    for i in range(len(v)):
        for j in range(len(v)):
            if s[i] > 0 > s[j]:
                out.append(v[i] + (v[j] - v[i]) * s[i] / (s[i] - s[j]))
    out = np.array(out)
    return hull(out) if np.ptp(out[:, 2]) > 2e-5 else None


P, SEG = 0.002, 24


def thread(profile, lo, hi):  # wedges of a ridge: profile (radius, phase) corners, right-handed
    pieces = []
    for n in range(int(np.floor((lo / P - 1.5) * SEG)), int(np.ceil((hi / P + 1.5) * SEG))):
        v = []
        for k in (n, n + 1):
            th = 2 * np.pi * k / SEG
            v += [(r * np.cos(th), r * np.sin(th), P * (ph + k / SEG)) for r, ph in profile]
        v = np.array(v)
        for z, keep in ((lo, 1), (hi, -1)):
            v = clip(v, z, keep) if v is not None else None
        if v is not None:
            pieces.append(hull(v))
    return pieces


def prism(points, z0, z1):
    return np.array([(x, y, z) for z in (z0, z1) for x, y in points])


NUT_Z, NUT_TIP, NUT_GROOVE, NUT_FLAT = (0.012656, 0.025656), 0.006229, 0.007871, 0.01201
BOLT_Z, BOLT_ROOT, BOLT_CREST = (0.010, 0.035), 0.005883, 0.00738
BOLT_FROM = 0.0195  # (below it the bolt is inside the board: the plate's top is at 0.0215 in the bolt's frame)
nut = thread([(NUT_TIP, -0.011), (NUT_GROOVE, -0.431), (NUT_GROOVE, 0.408)], *NUT_Z)
bolt = thread([(BOLT_ROOT, 0.0), (BOLT_ROOT, 1.0), (BOLT_CREST, 0.42), (BOLT_CREST, 0.58)], BOLT_FROM, BOLT_Z[1])
ring = [(BOLT_ROOT * np.cos(t), BOLT_ROOT * np.sin(t)) for t in 2 * np.pi * np.arange(16) / 16]
bolt.append(prism(ring, BOLT_FROM, BOLT_Z[1]))
nut_mesh = meshes[34][0] * a["newton/shape_scale"][34]
bolt_mesh = meshes[35][0] * a["newton/shape_scale"][35]
corner = nut_mesh[np.argmax(np.hypot(nut_mesh[:, 0], nut_mesh[:, 1]))]
first = np.degrees(np.arctan2(corner[1], corner[0])) % 60
inner = NUT_GROOVE + 0.0001
for k in range(6):
    t0, t1 = np.radians(first + 60 * k), np.radians(first + 60 * (k + 1))
    c = 1 / np.cos(np.radians(30))
    nut.append(prism([(r * c * np.cos(t), r * c * np.sin(t)) for r in (inner, NUT_FLAT) for t in (t0, t1)], *NUT_Z))


def shape_points(i, frame=None):
    v = meshes[i][0] * a["newton/shape_scale"][i]
    X = a["newton/shape_transform"][i]
    v = rot(X[3:], v) + X[:3]
    if frame is not None:
        v = rot(frame[1], v) + frame[0]
    return v


robot_hulls = []  # (robot body, points, friction)
body_of = {b: k for k, (bodies, _) in enumerate(GROUPS) for b in bodies}
for i in range(1, 17):
    b = int(a["newton/shape_body"][i])
    robot_hulls.append((body_of[b], hull(shape_points(i, offset[b])), float(a["newton/shape_material_mu"][i])))


def box(lo, hi):
    return np.array([(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])


board = []
for i in range(25, 34):
    v = shape_points(i)
    board.append(box(v.min(0), v.max(0)))
    print("board", str(a["newton/shape_label"][i]).split("/")[-1], v.min(0).round(4), v.max(0).round(4))
table = []
for i in range(17, 25):  # (the support, body 17, and the table, body 18, both fixed in the environment)
    s, X = a["newton/shape_scale"][i], a["newton/shape_transform"][i]
    b = int(a["newton/shape_body"][i]) + 1
    v = rot(X[3:], box(-s, s)) + X[:3]
    origin = a["mj/body_pos"][b] - task["env_origins"][0]
    v = rot(xyzw(a["mj/body_quat"][b]), v) + origin
    if v[:, 2].max() < -0.2 or v[:, 2].min() > 1.5:
        continue
    table.append(v)
    print("table", i, v.min(0).round(4), v.max(0).round(4))

# --- the policy's points, by robot body
pr, pb = task["pc_robot"], task["pc_robot_body"]
pr, pb = np.asarray(pr, float).reshape(-1, 3), np.asarray(pb).reshape(-1)
points = np.array([rot(offset[int(b)][1], p) + offset[int(b)][0] for p, b in zip(pr, pb)])
nut_points, bolt_points = (np.asarray(task[k], float).reshape(-1, 3) for k in ("pc_nut", "pc_bolt"))
out = []


def save(name, what, guard):
    (ROOT / "generated" / name).write_text(
        "// Generated by reference/export_scene.py from the source environment's model: " + what + "\n"
        "// Lengths in metres, quaternions x y z w. Robot bodies: base, 6 arm links (the last with the gripper's base), then\n"
        "// the gripper's: left outer knuckle and finger, left inner knuckle, left inner finger, the right ones (inner first).\n"
        + guard + "\n".join(out) + "\n}\n")
    out.clear()


def arr(name, v, kind="float"):
    v = np.asarray(v).reshape(-1)
    f = (lambda x: "%d" % x) if kind == "int" else (lambda x: (lambda s: s if ("." in s or "e" in s) else s + ".")("%.9g" % (x + 0.0)) + "f")
    lines = []
    row = ""
    for x in v:
        row += f(x) + ","
        if len(row) > 130:
            lines.append(row)
            row = ""
    if row:
        lines.append(row)
    out.append("SCENE_CONST %s %s[%d] = {\n%s};" % (kind, name, len(v), "\n".join(lines)))


def pieces(name, ps):
    arr(name + "Start", np.cumsum([0] + [len(p) for p in ps]), "int")
    arr(name + "Points", np.vstack(ps))
    out.append("constexpr int %sPieces = %d;" % (name, len(ps)))


arr("kParent", [r["parent"] for r in rows], "int")
arr("kJointRotation", [r["q"] for r in rows])
arr("kJointTranslation", [r["t"] for r in rows])
arr("kJointAxisZ", [r["axis"] for r in rows])
arr("kMass", [r["m"] for r in rows])
arr("kCom", [r["c"] for r in rows])
arr("kInertia", [[r["I"][0, 0], r["I"][1, 1], r["I"][2, 2], r["I"][0, 1], r["I"][0, 2], r["I"][1, 2]] for r in rows])
arr("kCoupled", [COUPLE.get(k, (0, 0))[0] for k in range(13)], "int")
arr("kCouplingMultiplier", [COUPLE.get(k, (0, 1.0))[1] for k in range(13)])
lim = np.asarray(task["joint_limits"]).reshape(-1, 12, 2)[0]
arr("kLower", lim[:, 0])
arr("kUpper", lim[:, 1])
arr("kSpeedLimit", np.asarray(task["joint_vel_limits"]).reshape(-1, 12)[0])
arr("kArmature", [3.0026, 1.2213, 1.3881, 0.1773, 0.0825, 0.3825] + [0.01] * 6)
arr("kStaticFriction", [11.0245, 9.346, 13.0557, 2.9885, 2.7909, 3.4482])
arr("kDynamicRatio", [0.8231, 0.858, 0.8167, 0.5906, 0.5904, 0.398])
arr("kViscous", [32.3425, 17.7669, 21.8401, 3.4105, 2.9387, 3.5182])
P7, Q7 = offset[7]
P16, Q16 = offset[16]
arr("kFingertipPosition", P16)  # the policy's point cloud frame, in the wrist's (robot body 6)
arr("kFingertipRotation", Q16)
nut_body = int(a["newton/shape_body"][34]) + 1
arr("kNutCom", a["mj/body_ipos"][nut_body])
R = mat(xyzw(a["mj/body_iquat"][nut_body]))
In = R @ np.diag(a["mj/body_inertia"][nut_body]) @ R.T / a["mj/body_mass"][nut_body]
arr("kNutInertiaPerMass", [In[0, 0], In[1, 1], In[2, 2], In[0, 1], In[0, 2], In[1, 2]])
arr("kGripperPoints", points)
arr("kGripperPointBody", [body_of[int(b)] for b in pb], "int")
arr("kNutPoints", nut_points)
arr("kBoltPoints", bolt_points)
save("robot.h", "its kinematics, inertias and joints, and the policy's points. Included for the host (scene) and the\n// device (dscene): src/scene.cuh.", "namespace SCENE\n{\n")
pieces("kNut", nut)
pieces("kBolt", bolt)
pieces("kBoard", board)
pieces("kTable", table)
pieces("kRobot", [h[1] for h in robot_hulls])
arr("kRobotPieceBody", [h[0] for h in robot_hulls], "int")
arr("kRobotPieceFriction", [h[2] for h in robot_hulls])
save("pieces.h", "the collision shapes as convex pieces.", "#pragma once\n#define SCENE_CONST static const\nnamespace pieces\n{\n")
print("nut", len(nut), "pieces, bolt", len(bolt), "robot hull vertices", [len(h[1]) for h in robot_hulls], [h[0] for h in robot_hulls])
print("nut com", a["mj/body_ipos"][nut_body], "inertia/m", np.diag(In), "mass", a["mj/body_mass"][nut_body], "hex corner at", first, "deg")
print("fingertip", P16, Q16)
for k, r in enumerate(rows):
    print(k, r["parent"], r["t"].round(5), r["q"].round(5), r["axis"], "m %.4f" % r["m"], r["c"].round(4), np.diag(r["I"]).round(6))

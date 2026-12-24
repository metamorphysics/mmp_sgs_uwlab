"""Audit: the compiled physics model and the task's constants, from the live source environment -> data/source_model.npz,
data/source_model.xml and a printed summary."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_env import source_env  # noqa: E402

OUT = HERE.parent / "data"
with source_env(8) as env:
    import mujoco
    import torch
    import warp as wp
    u = env.unwrapped
    obs, _ = env.reset()
    print("obs", {k: tuple(v.shape) for k, v in obs.items()})
    backend = u.sim.backend_manager.backend
    model, solver, mjm = backend.model, backend.solver, backend.solver.mj_model
    mujoco.mj_saveLastXML(str(OUT / "source_model.xml"), mjm) if False else None
    try:
        mujoco.mj_saveModel(mjm, str(OUT / "source_model.mjb"), None)
    except Exception as e:
        print("save mjb:", e)
    out, meshes = {}, {}
    for name in dir(model):
        if name.startswith("_"):
            continue
        try:
            v = getattr(model, name)
        except Exception:
            continue
        if isinstance(v, wp.array):
            try:
                out["newton/" + name] = v.numpy()
            except Exception:
                pass
        elif isinstance(v, list) and v and isinstance(v[0], str):
            out["newton/" + name] = np.array(v)
    for i, s in enumerate(model.shape_source):
        if s is not None and hasattr(s, "vertices") and int(out["newton/shape_world"][i]) in (-1, 0):
            meshes[i] = (np.asarray(s.vertices), np.asarray(s.indices).reshape(-1, 3))
    for name in dir(mjm):
        if name.startswith("_"):
            continue
        v = getattr(mjm, name)
        if isinstance(v, np.ndarray):
            out["mj/" + name] = v
    opt = {k: (getattr(mjm.opt, k).tolist() if isinstance(getattr(mjm.opt, k), np.ndarray) else getattr(mjm.opt, k))
           for k in dir(mjm.opt) if not k.startswith("_") and isinstance(getattr(mjm.opt, k), (int, float, np.ndarray))}
    robot = u.scene["robot"]
    pc = u.observation_manager._group_obs_term_cfgs["pointcloud"][0].func
    task = dict(joint_names=robot.joint_names, body_names=robot.body_names,
                pc_robot=pc._robot_local.cpu().numpy(), pc_robot_body=pc._robot_body_ids.cpu().numpy(),
                pc_nut=pc._rod_local.cpu().numpy(), pc_bolt=pc._board_local.cpu().numpy(), pc_frame=pc._frame_body_idx,
                default_joint_pos=wp.to_torch(robot.data.default_joint_pos).cpu().numpy(),
                joint_limits=wp.to_torch(robot.data.joint_pos_limits).cpu().numpy(),
                joint_vel_limits=wp.to_torch(robot.data.joint_vel_limits).cpu().numpy(),
                mj_opt=opt, solver={k: str(v) for k, v in vars(solver).items() if isinstance(v, (int, float, bool, str))},
                env_origins=u.scene.env_origins.cpu().numpy(), action_dim=u.action_manager.total_action_dim,
                max_episode_length=u.max_episode_length)
    pickle.dump(dict(arrays=out, meshes=meshes, task=task), open(OUT / "source_model.pkl", "wb"))
    print("mj_opt", json.dumps(opt, default=str))
    print("nbody", mjm.nbody, "nv", mjm.nv, "nq", mjm.nq, "neq", mjm.neq, "ngeom", mjm.ngeom, "nu", mjm.nu, "ntendon", mjm.ntendon)
    for i in range(mjm.nbody):
        print("body", i, mjm.body(i).name[-60:], "parent", mjm.body_parentid[i], "mass %.5f" % mjm.body_mass[i],
              "I", np.round(mjm.body_inertia[i], 7), "gravcomp", mjm.body_gravcomp[i])
    for j in range(mjm.njnt):
        d = mjm.jnt_dofadr[j]
        print("jnt", j, mjm.joint(j).name[-50:], "type", mjm.jnt_type[j], "range", mjm.jnt_range[j], "lim", mjm.jnt_limited[j],
              "arm", mjm.dof_armature[d], "damp", mjm.dof_damping[d], "fric", mjm.dof_frictionloss[d], "actfrc", mjm.jnt_actfrcrange[j])
    for e in range(mjm.neq):
        print("eq", e, "type", mjm.eq_type[e], "obj", mjm.eq_obj1id[e], mjm.eq_obj2id[e], "data", np.round(mjm.eq_data[e], 5),
              "solref", mjm.eq_solref[e], "solimp", mjm.eq_solimp[e], "active", mjm.eq_active0[e])
    for a in range(mjm.nu):
        print("act", a, mjm.actuator_trnid[a], mjm.actuator_gainprm[a][:3], mjm.actuator_biasprm[a][:3], mjm.actuator_forcerange[a])
    lab = out["newton/shape_label"]
    for i in range(len(lab)):
        if int(out["newton/shape_world"][i]) in (-1, 0):
            nv = meshes[i][0].shape[0] if i in meshes else 0
            print("shape", i, str(lab[i]).replace("/World/envs/env_0/", "")[-75:], "type", out["newton/shape_type"][i], "body",
                  out["newton/shape_body"][i], "scale", np.round(out["newton/shape_scale"][i], 4), "nv", nv, "mu %.3f" %
                  out["newton/shape_material_mu"][i], "gap", out["newton/shape_gap"][i], "flags", out["newton/shape_flags"][i])

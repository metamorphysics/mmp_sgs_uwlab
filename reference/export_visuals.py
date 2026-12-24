"""The scene's visual meshes and their materials from the source's USD stage, in their bodies' frames -> an .npz for
tools/render_video.py.  python reference/export_visuals.py out.npz"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_env import source_env  # noqa: E402

out, info = {}, []
with source_env(1) as env:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = env.unwrapped.sim.stage
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0"), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        path = str(prim.GetPath())
        visible = UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
        purpose = str(UsdGeom.Imageable(prim).ComputePurpose())
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        where = body if body else stage.GetPrimAtPath("/World/envs/env_0")
        T = np.array(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(where).GetInverse())
        k = len(info)
        groups = [("", None)]
        color, textures, name = (-1, -1, -1), [], ""
        mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        def look(material):
            c, t, rest = (-1, -1, -1), [], []
            for s in Usd.PrimRange(material.GetPrim(), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
                if s.IsA(UsdShade.Shader):
                    for i in UsdShade.Shader(s).GetInputs():
                        v = i.Get()
                        if v is None:
                            continue
                        b = i.GetBaseName()
                        if b in ("diffuseColor", "diffuse_color_constant", "diffuse_tint", "base_color_constant", "baseColor") and i.GetTypeName().type.typeName.startswith("GfVec3"):
                            c = tuple(v)
                        elif "Asset" in type(v).__name__ or b == "file":
                            t.append(f"{b}={getattr(v, 'resolvedPath', v) or v}")
                        elif "ough" in b or "etal" in b:
                            rest.append(f"{b}={v}")
            return c, t, rest
        if mat:
            color, textures, rest = look(mat)
            name = str(mat.GetPath()).split("/")[-1] + " " + ";".join(rest)
        kind = prim.GetTypeName()
        if kind == "Mesh":
            g = UsdGeom.Mesh(prim)
            v = np.array(g.GetPointsAttr().Get(), np.float64)
            count, idx = np.array(g.GetFaceVertexCountsAttr().Get()), np.array(g.GetFaceVertexIndicesAttr().Get())
            start = np.concatenate(([0], np.cumsum(count)[:-1]))
            corner = np.concatenate([np.stack((start[count > j + 2], start[count > j + 2] + j + 1, start[count > j + 2] + j + 2), 1) for j in range(max(count.max() - 2, 0))])
            face = np.concatenate([np.flatnonzero(count > j + 2) for j in range(max(count.max() - 2, 0))])
            out[f"v{k}"] = (np.c_[v, np.ones(len(v))] @ T)[:, :3].astype(np.float32)
            out[f"f{k}"], out[f"face{k}"] = idx[corner].astype(np.int32), face.astype(np.int32)
            st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            if st and st.HasValue():
                uv = np.array(st.ComputeFlattened(), np.float32)
                out[f"uv{k}"] = uv[corner] if len(uv) == len(idx) else uv[idx[corner]] if len(uv) == len(v) else np.zeros((len(corner), 3, 2), np.float32)
            for j, sub in enumerate(UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()):
                sm = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
                c, t, rest = look(sm) if sm else ((-1, -1, -1), [], [])
                out[f"subset{k}_{j}"] = np.array(sub.GetIndicesAttr().Get(), np.int32)
                out[f"subsetlook{k}_{j}"] = np.array([str(sm.GetPath()).split("/")[-1] if sm else "", str(c), str(t), str(rest)])
            dc = g.GetDisplayColorAttr().Get()
            if dc and len(dc) == 1 and color[0] < 0:
                color = tuple(dc[0])
        else:
            out[f"xf{k}"] = T
            for q in ("size", "radius", "height"):
                at = prim.GetAttribute(q)
                if at and at.Get() is not None:
                    out[f"{q}{k}"] = at.Get()
        info.append((path, kind, str(body.GetPath()).split("/")[-1] if body else "", str(visible), purpose, str(tuple(round(float(x), 3) for x in color)), name, "|".join(textures)))
    out["info"] = np.array(info)
np.savez_compressed(sys.argv[1], **out)
for i in info:
    print("PRIM", i)

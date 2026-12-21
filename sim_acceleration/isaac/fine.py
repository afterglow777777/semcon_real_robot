"""Surface points of the arm and the gripper, sampled from the same robot file the simulator loads (read only). Writes fine.npz here."""

import json
import os
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(os.environ["CONSPACE"])
V = 0.009
g = json.loads((ROOT / "outputs/taskgeo_vendor/models/gripper_cheap/gripper.json").read_text())
mat = lambda m: np.array([[m[i][j] for j in range(4)] for i in range(4)]).T


def thin(P, v):
    k = np.floor(P / v).astype(int)
    _, i, n = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    i = i.ravel()
    c = np.stack([np.bincount(i, P[:, j]) / n for j in range(3)], 1)
    d = np.linalg.norm(P - c[i], axis=1)
    o = np.lexsort((d, i))
    return P[o[np.r_[True, np.diff(i[o]) > 0]]]  # a real surface point per cell


st = Usd.Stage.Open(str(ROOT / "assets/robots/elfin3pro_gripper_cheap.usda"))
C = UsdGeom.XformCache()
root = st.GetDefaultPrim().GetName()
out = {}
rng = np.random.default_rng(0)
for b in [f"elfin_link{i}" for i in range(1, 7)] + ["gc_body"]:
    body = st.GetPrimAtPath(f"/{root}/{b}")
    inv = np.linalg.inv(mat(C.GetLocalToWorldTransform(body)))
    S = []
    for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) and "collisions" not in str(p.GetPath()):
            continue
        M = inv @ mat(C.GetLocalToWorldTransform(p))
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            v = np.asarray(m.GetPointsAttr().Get(), float)
            n = np.asarray(m.GetFaceVertexCountsAttr().Get())
            i = np.asarray(m.GetFaceVertexIndicesAttr().Get())
            e = np.r_[0, np.cumsum(n)]
            f = [[i[a], i[a + j], i[a + j + 1]] for a, k in zip(e[:-1], n) for j in range(1, k - 1)]
        elif p.IsA(UsdGeom.Cube):
            q = trimesh.creation.box([UsdGeom.Cube(p).GetSizeAttr().Get()] * 3)
            v, f = q.vertices, q.faces
        else:
            continue
        q = trimesh.Trimesh(v @ M[:3, :3].T + M[:3, 3], f, process=False)
        S.append(trimesh.sample.sample_surface(q, max(2000, int(q.area / V**2 * 12)), seed=1)[0])
    P = thin(np.concatenate(S), V)
    out[b] = P
    print(b, "points", len(P), P.min(0).round(4), P.max(0).round(4))
G = g["gripper"]
out.update(
    finger=np.array(
        [
            G["finger_thickness_mm"] / 1000,
            G["finger_width_mm"] / 1000,
            *g["finger_z_bounds_m"],
            G["max_gap_mm"] / 2000,
        ]
    )
)
print("finger thickness, width, from, to, max half gap", out["finger"])
np.savez(Path(__file__).with_name("fine.npz"), **out)

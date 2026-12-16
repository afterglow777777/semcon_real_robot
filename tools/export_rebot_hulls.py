#!/usr/bin/env python3
"""Convex hulls of the reBot B601-RS links from the project's USD, in the link frames of rebot_kin.json -> JSON on stdout.
Same recipe as the running worker's robot model (semcon/sim_worker.py `_install_link_spheres`): one hull per collision mesh.

    ~/envs/xchenkp/bin/python tools/export_rebot_hulls.py <rebot_b601_gripper_cheap.usda> > assets/rebot_hulls.json
"""
import json
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

st = Usd.Stage.Open(sys.argv[1])
geo = st.GetDefaultPrim().GetPath().AppendPath("Geometry")
cache, out = UsdGeom.XformCache(), {}
for link in ["base_link"] + [f"link{i}" for i in range(1, 7)]:
    root = st.GetPrimAtPath(geo.AppendPath(link))
    W = cache.GetLocalToWorldTransform(root).GetInverse()
    out[link] = []
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if p.GetTypeName() != "Mesh":
            continue
        M = np.array(cache.GetLocalToWorldTransform(p) * W)               # row-vector convention
        V = np.c_[np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float), np.ones(len(UsdGeom.Mesh(p).GetPointsAttr().Get()))] @ M
        H = ConvexHull(V[:, :3])
        out[link].append(dict(name=p.GetName(), collision=p.HasAPI(UsdPhysics.CollisionAPI), V=np.round(V[H.vertices, :3], 5).tolist()))
json.dump(out, sys.stdout)

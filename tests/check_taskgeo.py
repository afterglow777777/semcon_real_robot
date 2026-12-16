#!/usr/bin/env python3
"""TaskGeo on the GPU (taskgeo_gpu.py) against the original planner, on pictures that were already taken: time, memory, same grasp?

    python tests/check_taskgeo.py runs/t01/*/obs_s*.npz runs/t01/*/wrist_*look.npz          needs the weights, no robot

Every picture is segmented by SAM; the first things standing on the table are the targets. Grasps are asked for with and without
straight-down candidates, as the upper stack does.
"""
import argparse
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--table_z", type=float, help="height of the table in the frame of the pictures; default: config.TABLE_Z")
ap.add_argument("--targets", type=int, default=2, help="per picture")
ap.add_argument("--gb", type=float, help="allow this much GPU memory only")
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_real as RR  # noqa: E402
from conspace.sim import grounding as GR  # noqa: E402

if a.gb:
    torch.cuda.set_per_process_memory_fraction(a.gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
table_z = RR.C.TABLE_Z if a.table_z is None else a.table_z
original = GR.TaskGeoGrasp()
RR.C.TASKGEO_GPU = True
models = RR.load_models()
gpu = models["taskgeo"]
import fast_v3_er2 as F  # noqa: E402
everything = F.FastEverything(models["grounder"].sam, nx=32, ny=20)
print(torch.cuda.get_device_name(), "| torch", torch.__version__, "| models", round(torch.cuda.memory_allocated() / 2**30, 1), "GB")

rows = []
for f in a.files:
    z = np.load(f)
    K, T = z["K"], z["T_w_cam"].astype(float).copy()
    T[2, 3] -= table_z
    P, ok = GR.backproject(z["depth"].astype(float), dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]), T)
    parts = []
    for m in everything(z["rgb"]):
        q = P[cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ok]
        q = q[q[:, 2] > 0.004]
        if len(q) >= 150 and np.ptp(np.percentile(q[:, :2], (2, 98), axis=0), axis=0).max() < 0.2 and q[:, 2].max() < 0.3:
            parts.append(q)
    for q in parts[:a.targets]:
        for td in (True, False):
            t, r = [], []
            for g in (original, gpu, gpu):                                        # the second GPU run counts: the first may allocate
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r.append(g.plan(P[ok], T, q, top_down=td))
                t.append(1000 * (time.perf_counter() - t0))
            (A, ia), (B, ib) = r[0], r[2]
            same = ia["reason"] == ib["reason"] if not A or not B else np.abs(A[0]["T"] - B[0]["T"]).max() < 1e-6
            rows.append((z["rgb"].shape[1], t[0], t[2], same))
            if not same:
                print("  differs:", f, "straight down" if td else "no straight down", [round(x["score"], 4) for x in A[:3]], [round(x["score"], 4) for x in B[:3]])
for w in sorted({r[0] for r in rows}, reverse=True):
    r = np.array([x[1:] for x in rows if x[0] == w], float)
    print(f"pictures {w} wide: {len(r)} queries | original median {np.median(r[:, 0]):.0f} ms, worst {r[:, 0].max():.0f} | GPU median {np.median(r[:, 1]):.0f} ms, "
          f"worst {r[:, 1].max():.0f} | same first grasp {int(r[:, 2].sum())}/{len(r)}")
print("GPU memory, SAM and TaskGeo together: peak", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GB")

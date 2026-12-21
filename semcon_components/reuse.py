"""Where the existing modules are. Only imported from, never written to; every place can be changed by an environment variable."""
import os
import sys
from pathlib import Path

HOME = Path.home()
REPO = Path(__file__).resolve().parents[1]
_LOCAL_CONSPACE = REPO / "upper" / "conspace"
_LOCAL_SAM2 = _LOCAL_CONSPACE / "third_party" / "models" / "sam2.1-hiera-large"

UFCA = Path(os.environ.get("SEMCON_UFCA", HOME / "semcon_accel_lab/vendor"))
CONSPACE = Path(os.environ.get("SEMCON_CONSPACE", _LOCAL_CONSPACE if _LOCAL_CONSPACE.is_dir() else HOME / "conspace"))
SAM2 = Path(
    os.environ.get(
        "SEMCON_SAM2",
        _LOCAL_SAM2 if _LOCAL_SAM2.is_dir() else CONSPACE / "third_party/models/sam2.1-hiera-large",
    )
)
RUCKIG = {(3, 12): HOME / "semcon_isaac_v0/libs", (3, 10): HOME / "semcon_pro2_v2/libs"}


def need(path) -> None:
    if path is not None and str(path) not in sys.path:
        sys.path.append(str(path))


def ruckig():
    try:
        import ruckig as r
    except ModuleNotFoundError:
        need(os.environ.get("SEMCON_RUCKIG") or RUCKIG.get(sys.version_info[:2]))
        import ruckig as r
    return r


def ufca():
    try:
        from ufca_ik.ufca_ik_c import UfcaIKC
    except ModuleNotFoundError:
        need(UFCA)
        from ufca_ik.ufca_ik_c import UfcaIKC
    return UfcaIKC


TASKGEO = Path(os.environ.get("SEMCON_TASKGEO", REPO))


def taskgeo(warm=True):
    """TaskGeo on the GPU on what the camera saw, without completing the shape (ObservedPlanner). .plan(points, T_cam, part)."""
    need(TASKGEO), need(CONSPACE)
    try:
        from sim_acceleration.bench_taskgeo import gpu, warmup
        g = gpu()
        if warm:
            warmup(g)
        g.planner.observed_only = True
        return g
    except ModuleNotFoundError:
        import numpy as np
        from conspace.sim import grounding as GR

        os.environ["TASKGEO_FROZEN_ROOT"] = str(GR.VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1")
        os.environ["RGI14_GEOMETRY_CONFIG"] = str(GR.VENDOR / "models" / "gripper_cheap" / "gripper.json")
        need(GR.VENDOR / "taskgeo_backend_pkg")
        import taskgeo_gpu

        taskgeo_gpu.install(None, completion=False)
        g = GR.TaskGeoGrasp(device="cuda")
        if warm:
            rng = np.random.default_rng(0)
            obj_w = np.c_[rng.uniform(0.32, 0.37, 240), rng.uniform(-0.15, -0.10, 240), rng.uniform(0.005, 0.045, 240)]
            tab_w = np.c_[rng.uniform(0.25, 0.45, 400), rng.uniform(-0.22, -0.02, 400), rng.uniform(-0.002, 0.002, 400)]
            T_cam = np.eye(4)
            T_cam[:3, 3] = [0.65, 0.0, 0.45]
            try:
                g.plan(np.vstack([obj_w, tab_w]), T_cam, obj_w, top_down=True)
            except Exception:  # noqa: BLE001
                pass
        return g

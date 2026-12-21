"""Where the existing modules are. Only imported from, never written to; every place can be changed by an environment variable."""
import os
import sys
from pathlib import Path

HOME = Path.home()
UFCA = Path(os.environ.get("SEMCON_UFCA", HOME / "semcon_accel_lab/vendor"))
SAM2 = Path(os.environ.get("SEMCON_SAM2", HOME / "conspace/third_party/models/sam2.1-hiera-large"))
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
    need(UFCA)
    from ufca_ik.ufca_ik_c import UfcaIKC
    return UfcaIKC


TASKGEO = Path(os.environ.get("SEMCON_TASKGEO", Path(__file__).resolve().parents[1]))
CONSPACE = Path(os.environ.get("SEMCON_CONSPACE", HOME / "conspace"))


def taskgeo(warm=True):
    """TaskGeo on the GPU on what the camera saw, without completing the shape (ObservedPlanner). .plan(points, T_cam, part)."""
    need(TASKGEO), need(CONSPACE)
    from sim_acceleration.bench_taskgeo import gpu, warmup
    g = gpu()
    if warm:
        warmup(g)
    g.planner.observed_only = True
    return g

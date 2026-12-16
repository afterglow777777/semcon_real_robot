"""Brain's physical-attribute estimate -> grip-force plan, slip update and estimate check.

Design doc (触觉目标): the brain gives attributes, not forces. The robot side turns them into an order-of-magnitude
initial grip force via the friction cone with a safety factor, capped by fragility:

    F_init = min( k * m * (g + a) / (2 * mu),  F_max(fragility) )        per finger, 2 = two pad contacts

then converges on slip (worker: trial lift, transport monitor and static hold windows raise the force on translational
or rotational micro-slip, and on a measured load that needs more; lowering is an ablation, ExecConfig.relax_grip).
GripperCheap is rated 20 N per finger and that limit is never exceeded.

"偏差过大时触发慢路径": the estimate exists to give the force loop its order of magnitude, and "刚性物体的可行握力区间宽，
估计差几倍也能收敛". So a deviation is too large exactly when the force loop cannot absorb it: the measured load needs
more than the cap the estimated fragility allows. That is physics_mismatch (slow path). Any other deviation is a
calibration record (estimate and measurement stored with the beat), not a reason to drop the rest of the chunk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

G = 9.81
F_RATED_N = 20.0            # GripperCheap rated force per finger (hardware fidelity)
F_MIN_N = 1.0               # below this the pads do not seat reliably
SAFETY_K = 1.5
SLIP_GROWTH = 1.3           # force multiplier per detected incipient slip
SLIP_RATIO = 0.8            # incipient slip when |f_t| / f_n exceeds this fraction of mu

MU_BY_MATERIAL = {"ceramic": 0.5, "glass": 0.4, "metal": 0.4, "plastic": 0.5, "wood": 0.6, "paper": 0.6,
                  "fabric": 0.7, "rubber": 0.9, "food": 0.5, "unknown": 0.4}
MU_BY_FRICTION = {"low": 0.3, "medium": 0.5, "high": 0.8}
CAP_BY_FRAGILITY = {"rigid": F_RATED_N, "moderate": 10.0, "fragile": 4.0}
A_MAX = {"default": 2.0, "liquid": 0.8}            # m/s^2 transport acceleration limit
DEFAULT_PHYSICAL = {"mass_g": [100, 500], "material": "unknown", "fragility": "moderate"}


@dataclass
class GripPlan:
    f_init_n: float          # initial per-finger normal force
    f_cap_n: float           # never exceed (fragility cap, rated force)
    mu_est: float
    mass_lo_kg: float
    mass_hi_kg: float
    a_max: float
    keep_upright: bool
    over_cap: bool           # the estimate says the hold needs more than the cap allows

    def to_dict(self) -> dict:
        return asdict(self)


def grip_plan(physical: dict | None) -> GripPlan:
    p = dict(DEFAULT_PHYSICAL)
    p.update(physical or {})
    lo, hi = (float(x) / 1000.0 for x in p["mass_g"])
    mu = MU_BY_FRICTION.get(p.get("friction") or "unknown") or MU_BY_MATERIAL.get(p.get("material", "unknown"), 0.4)
    liquid = bool(p.get("contains_liquid", False))
    a = A_MAX["liquid"] if liquid else A_MAX["default"]
    cap = min(CAP_BY_FRAGILITY[p.get("fragility", "moderate")], F_RATED_N)
    need = SAFETY_K * hi * (G + a) / (2.0 * mu)
    f0 = min(max(need, F_MIN_N), cap)
    return GripPlan(f_init_n=round(f0, 3), f_cap_n=cap, mu_est=mu, mass_lo_kg=lo, mass_hi_kg=hi, a_max=a,
                    keep_upright=liquid, over_cap=need > cap)


def full_force_plan() -> GripPlan:
    """E4 ablation: always clamp at the rated force (what v6 did)."""
    return GripPlan(f_init_n=F_RATED_N, f_cap_n=F_RATED_N, mu_est=0.4, mass_lo_kg=0.0, mass_hi_kg=10.0, a_max=2.0,
                    keep_upright=False, over_cap=False)


def on_slip(f_now: float, plan: GripPlan) -> float:
    """Next force after an incipient slip; equals the cap when the cap is reached."""
    return min(plan.f_cap_n, max(f_now * SLIP_GROWTH, f_now + 0.5))


def incipient_slip(ratio_t_over_n: float, plan: GripPlan) -> bool:
    return ratio_t_over_n > SLIP_RATIO * plan.mu_est


def check_estimate(plan: GripPlan, lift: dict | None) -> tuple[bool, str]:
    """(mismatch, detail): the measured load needs more grip force than the fragility cap allows."""
    if not lift or lift.get("need_n") is None:
        return False, ""
    if lift.get("over_cap"):
        m = 1000.0 * float(lift.get("mass_kg") or 0.0)
        return True, (f"measured load {m:.0f} g needs {lift['need_n']:.1f} N per finger, above the "
                      f"{plan.f_cap_n:.1f} N cap of the estimated fragility")
    return False, ""


def calibration(plan: GripPlan, lift: dict | None) -> dict:
    """Estimate vs measurement, stored with the beat (a free physical label for calibrating the brain)."""
    if not lift or lift.get("mass_kg") is None:
        return {}
    m = float(lift["mass_kg"])
    mid = (plan.mass_lo_kg * plan.mass_hi_kg) ** 0.5 if plan.mass_lo_kg > 0 else plan.mass_hi_kg
    return dict(est_mass_g=[round(1000 * plan.mass_lo_kg), round(1000 * plan.mass_hi_kg)],
                meas_mass_g=round(1000 * m, 1), log10_ratio=round(float(np.log10(max(m, 1e-4) / max(mid, 1e-4))), 2),
                within_estimate=bool(plan.mass_lo_kg <= m <= plan.mass_hi_kg))


def keyword_prior(object_name: str) -> dict:
    """Coarse attribute prior by object noun, used only to fill v0.4 -> SemCon v1 converted labels that lack physics
    (marked as such in the data). Not used at inference."""
    n = (object_name or "").lower()
    table = [
        (("egg", "chip", "cracker", "cookie", "bread"), dict(mass_g=[20, 150], material="food", fragility="fragile")),
        (("glass", "wine", "jar"), dict(mass_g=[150, 900], material="glass", fragility="moderate")),
        (("mug", "cup", "bowl", "plate", "dish"), dict(mass_g=[150, 500], material="ceramic", fragility="moderate")),
        (("can", "soup", "sauce", "pot", "pan", "kettle", "spoon", "fork", "knife", "utensil"),
         dict(mass_g=[80, 1200], material="metal", fragility="rigid")),
        (("bottle", "ketchup", "dressing", "milk", "juice", "carton"),
         dict(mass_g=[150, 1100], material="plastic", fragility="moderate", contains_liquid=True)),
        (("box", "cheese", "butter", "pudding", "book", "paper", "card"),
         dict(mass_g=[50, 600], material="paper", fragility="moderate")),
        (("towel", "cloth", "sock", "shirt", "rag"), dict(mass_g=[20, 300], material="fabric", fragility="rigid")),
        (("block", "cube", "toy", "lego"), dict(mass_g=[20, 300], material="plastic", fragility="rigid")),
        (("drawer", "door", "lid", "handle", "knob", "microwave", "cabinet"),
         dict(mass_g=[200, 3000], material="wood", fragility="rigid")),
    ]
    for keys, prior in table:
        if any(k in n for k in keys):
            return dict(prior)
    return dict(DEFAULT_PHYSICAL)

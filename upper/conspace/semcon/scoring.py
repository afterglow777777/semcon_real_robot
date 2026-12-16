"""Scoring after an episode (simulator truth is read only here, after sim.finalize()).

Includes the crush rule from the design doc: the simulator does not model crushing, so a fragile or deformable
object whose peak pad force exceeded its limit counts as a failure. Limits are per finger, by object category.
"""
from __future__ import annotations

# body-name prefix -> (category, per-finger force limit in N); LIBERO object names
CRUSH_LIMIT_N = {
    "chocolate_pudding": ("paper box", 8.0),
    "cream_cheese": ("paper box", 8.0),
    "butter": ("paper box", 8.0),
    "milk": ("carton", 10.0),
    "orange_juice": ("carton", 10.0),
    "ketchup": ("plastic bottle", 12.0),
    "new_salad_dressing": ("plastic bottle", 12.0),
    "wine_bottle": ("glass", 15.0),
    "porcelain_mug": ("ceramic", 15.0),
    "white_yellow_mug": ("ceramic", 15.0),
    "red_coffee_mug": ("ceramic", 15.0),
    "akita_black_bowl": ("ceramic", 15.0),
    "white_bowl": ("ceramic", 15.0),
    "plate": ("ceramic", 15.0),
}


def crush_violations(max_pad_force_by_body: dict[str, float]) -> list[dict]:
    out = []
    for body, f in max_pad_force_by_body.items():
        for prefix, (cat, lim) in CRUSH_LIMIT_N.items():
            if body.startswith(prefix) and f > lim:
                out.append(dict(body=body, category=cat, peak_n=round(f, 2), limit_n=lim))
    return out


def score_episode(sim) -> dict:
    """Must be called after sim.finalize(); the SimClient guard enforces it."""
    gp = sim.call(dict(cmd="goal_progress"))
    truth = sim.call(dict(cmd="object_truth"))
    crush = crush_violations(truth.get("max_pad_force_by_body") or {})
    success_sim = bool(gp.get("success"))
    return dict(success_sim=success_sim, success=success_sim and not crush, progress=gp.get("progress", 0.0),
                goals=gp.get("goals"), satisfied=gp.get("satisfied"), crush=crush,
                max_pad_force_n=truth.get("max_pad_force"))

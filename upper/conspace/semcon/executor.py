"""Executes one Contact Beat and reports verified events. The executor never re-plans for the brain:

  - no candidate passes the hard filters      -> unsatisfiable (no fallback to a rejected candidate)
  - no collision-free, reachable candidate     -> unsatisfiable (no "least colliding" candidate)
  - next step infeasible for every candidate   -> unsatisfiable (lookahead inside grasp selection)
  - motion planner finds no path               -> plan_failed, nothing moves
  - grip without two-pad contact               -> no_contact
  - slip in the lift test / transport          -> slip
  - place blocked or far from the goal         -> stuck / not_reached (object still held)

Phases follow the beat: pre_contact (ground, filter, select, approach), contacting (grip force from the physical
estimate, lift test, slip convergence), post_contact (place / push / pull / press / lift / release) and verify.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semcon import physics as PH
from semcon.beat import DISTANCE_M
from semcon.constraints import HardFilter, KeepClear, filter_candidates, rank_by_com, forward_tip_candidates
from semcon.events import Event, EventKind, fail_event, success_event
from semcon.held import held_geometry
from semcon.perception import (Grounder, GroundingError, Obs, entry_vector, env_points_w, load_obs,
                               target_points_w, to_world)
from semcon.verify import (verify_hold, verify_holding, verify_place, verify_press, verify_push,
                           verify_release)

POSTCONDITION_MOTIONS = {"placed_in_region": ("place",), "displaced": ("push", "pull"), "pressed": ("press",),
                         "holding": ("lift",), "contact_released": ("release",)}

PUSH_STOP_N = 12.0
PRESS_STOP_N = 8.0
LIFT_TEST_DZ = 0.012
TRANSIT_Z = 0.20            # above the table, after a grasp
HIGH_CLEARANCE_Z = 0.30


@dataclass
class ExecConfig:
    use_constraints: bool = True      # approach / keep-clear / entry / holding hard constraints
    use_lookahead: bool = True        # next-step feasibility inside grasp selection
    force_control: bool = True        # False: clamp at the rated 20 N (E4 ablation)
    relax_grip: bool = False          # ablation, not the v1 design: also lower the force toward the measured load
    verify_vision: bool = True
    approach_mm: float = 55.0
    lateral_tol_mm: float = 25.0


@dataclass
class Held:
    target_object: str
    geometry: dict                    # semcon.held.held_geometry: shape in the TCP frame, fixed at contact
    plan: PH.GripPlan
    src_bbox: list[int]
    ref_depth: Any = None             # depth image of the photo pose before the grasp (for vision checks)
    cluster_t: Any = None


@dataclass
class BeatResult:
    events: list[Event]
    held: Held | None
    measured: dict = field(default_factory=dict)
    log: dict = field(default_factory=dict)


def observe(sim, tag: str, table_z: float) -> Obs:
    return load_obs(sim.call(dict(cmd="capture", tag=tag)), table_z)


class BeatExecutor:
    def __init__(self, sim, grounder: Grounder, taskgeo, tip, table_z: float, cfg: ExecConfig | None = None):
        self.sim, self.gr, self.tg, self.tip = sim, grounder, taskgeo, tip
        self.table_z = float(table_z)
        self.cfg = cfg or ExecConfig()

    # ------------------------------------------------------------------ helpers
    def _call(self, **req) -> dict:
        r = self.sim.call(req)
        if r.get("trace"):
            raise RuntimeError(f"worker error in {req['cmd']}: {r.get('error')}\n{r['trace']}")
        return r

    def _retract(self, env_w, log: dict, open_w: float = 0.09) -> bool:
        r = self._call(cmd="retract_photo", env_pts_w=env_w, open_w=open_w)
        log.setdefault("retract", []).append(dict(ok=r.get("ok"), detail=r.get("detail")))
        return bool(r.get("ok"))

    def _abort_grasp(self, T_pre, env_w, log):
        self._call(cmd="open_gripper", width_m=0.09)
        self._call(cmd="move_linear", T=T_pre, seconds=0.5)
        self._retract(env_w, log)

    # ------------------------------------------------------------------ main entry
    def run(self, beat: dict, obs: Obs, held: Held | None) -> BeatResult:
        cfg = self.cfg
        bid = beat["beat_id"]
        pre, con, post = beat["pre_contact"], beat["contacting"], beat["post_contact"]
        topo, motion = con["topology"], post["motion"]
        dirs = obs.dirs
        log: dict[str, Any] = dict(beat_id=bid, topology=topo, motion=motion, cfg=cfg.__dict__.copy())
        events: list[Event] = []
        measured: dict[str, Any] = {}

        approach = pre["approach"] if cfg.use_constraints else "any"
        entry_vec = entry_vector(post.get("entry"), dirs) if cfg.use_constraints else None
        holding = post.get("holding", "any") if cfg.use_constraints else "any"
        pc = beat.get("postcondition")
        if pc in POSTCONDITION_MOTIONS and motion not in POSTCONDITION_MOTIONS[pc]:
            return BeatResult([fail_event(EventKind.INVALID_PLAN, "pre_contact",
                                          f"postcondition {pc} cannot follow a {motion}", bid)], held, measured, log)
        if topo == "keep":
            if held is None:
                return BeatResult([fail_event(EventKind.INVALID_PLAN, "pre_contact", "keep without a held object", bid)],
                                  None, measured, log)
            ev = verify_holding(self._call(cmd="tactile"), bid, phase="contacting")    # keep = the hold still holds
            if ev.failed:
                self._call(cmd="open_gripper", width_m=0.09)
                return BeatResult([ev], None, measured, log)
            plan = held.plan
        else:
            plan = PH.grip_plan(con.get("physical")) if cfg.force_control else PH.full_force_plan()
        log["grip_plan"] = plan.to_dict()

        # ---------------- pre_contact: grounding
        place_spec, cluster = None, None
        try:
            if motion == "place":
                tgt = post["target"]
                xy, top, rec, desc = self.gr.place_target(obs, tgt["bbox_2d"], tgt["relation"], entry_vec)
                place_spec = dict(target_xy=[float(xy[0]), float(xy[1])], target_top_w=float(self.table_z + top),
                                  entry_vec=None if entry_vec is None else entry_vec.tolist(), holding=holding,
                                  relation=tgt.get("relation", "in"))
                log["place_target"] = dict(xy=place_spec["target_xy"], top_t=round(float(top), 4), desc=desc)
            if topo != "keep":
                part_pts, cluster, ginfo = self.gr.object(obs, pre["bbox_2d"], pre["contact_part"])
                log["grounding"] = ginfo
            regions = []
            if cfg.use_constraints:
                for kc in pre.get("keep_clear") or []:
                    regions.append((kc["part"], self.gr.region(obs, kc["bbox_2d"])))
            avoid_w = []
            for bb in (pre.get("transport") or {}).get("avoid") or []:
                avoid_w += np.round(to_world(self.gr.region(obs, bb), self.table_z), 4).tolist()
        except GroundingError as e:
            return BeatResult([fail_event(EventKind.GROUNDING_FAILED, "pre_contact", str(e), bid)], held, measured, log)

        # the scene minus the object being acted on: the target where it is now, or the held object where it is now
        # (in the hand, from the photo's TCP pose), never where it was picked from: that spot is empty, and its
        # 2 cm fringe can swallow the walls it stood against (a caddy's dividers next to a book)
        excl = cluster
        if excl is None and held is not None and (held.geometry or {}).get("held_pts_tcp"):
            Tn = np.asarray(obs.tcp, float)
            excl = np.asarray(held.geometry["held_pts_tcp"], float) @ Tn[:3, :3].T + Tn[:3, 3]
            excl[:, 2] -= self.table_z
        env_w = env_points_w(obs, exclude_t=excl,
                             focus_xy_t=None if place_spec is None else np.asarray(place_spec["target_xy"], float))
        tgt_w = target_points_w(obs, cluster) if topo != "keep" else []
        if place_spec is not None:
            place_spec["env_pts_w"] = env_w

        # ---------------- pre_contact + contacting
        if topo == "keep":
            events.append(success_event("contacting", f"keeping the hold on {held.target_object}", bid))
        else:
            filt = HardFilter(approach, dirs, KeepClear(regions), enabled=cfg.use_constraints)
            if topo == "grasp":
                cands, tinfo = self.tg.plan(obs.scene_pts, obs.T_t_cam, part_pts, top_down=(approach != "from_side"),
                                            extra=filt)
                open_w = 0.090
            else:
                from conspace.sim.contact_geometry import ContactGeometry
                d_word = post.get("direction") or ("down" if topo == "press" else None)
                track = dict(spatial_prior=dict(contact_topology="unilateral", contact_normal=None,
                                                action_direction=d_word),
                             motion_goal=dict(type="press" if topo == "press" else "push", direction=d_word),
                             constraints={})
                cands, tinfo = ContactGeometry(self.tg, dirs, tip=self.tip).ground(
                    track, obs.scene_pts, obs.T_t_cam, part_pts, cluster)
                cands = filter_candidates(cands, filt)
                if topo != "press" and motion in ("push", "pull") and post.get("direction") in dirs:
                    fwd = filter_candidates(forward_tip_candidates(part_pts, dirs[post["direction"]]), filt)
                    cands = cands[:64 - len(fwd)] + fwd
                open_w = 0.010
            log["taskgeo"] = {k: v for k, v in (tinfo or {}).items() if k in ("reason", "n_ranked", "error", "fallback")}
            log["filter"] = filt.summary()
            if not cands:
                why = (tinfo or {}).get("reason") or (tinfo or {}).get("error") or "no TaskGeo candidate"
                return BeatResult([fail_event(EventKind.UNSATISFIABLE, "pre_contact",
                                              f"no contact candidate satisfies the constraints ({why}; "
                                              f"rejected {dict(filt.rejected)})", bid)], held, measured, log)
            phys = con.get("physical") or {}
            if topo == "grasp" and phys.get("offset_com"):
                cands = rank_by_com(cands, cluster)
            cands_T, sym = [], []
            for c in cands[:64]:
                Tw = np.asarray(c["T"], float).copy()
                Tw[2, 3] += self.table_z
                cands_T.append(Tw.tolist())
                sym.append(bool(c.get("symmetric", True)))
            req = dict(cmd="select_grasp_strict", cands_T=cands_T, sym_flags=sym, open_w=open_w,
                       approach_mm=cfg.approach_mm, env_pts_w=env_w, target_pts_w=tgt_w)
            obj_w = None
            if topo == "grasp":
                sub = cluster[np.linspace(0, len(cluster) - 1, min(len(cluster), 400), dtype=int)]
                obj_w = np.round(to_world(sub, self.table_z), 4).tolist()
            if cfg.use_lookahead and place_spec is not None and topo == "grasp":
                req.update(obj_pts_w=obj_w, place=place_spec)
            sel = self._call(**req)
            log["select"] = dict(reasons=sel.get("reasons"), n_selected=len(sel.get("selected") or []),
                                 collision_examples=sel.get("collision_examples") or [])
            if not sel.get("ok"):
                return BeatResult([fail_event(EventKind.UNSATISFIABLE, "pre_contact",
                                              f"{sel.get('detail')} ({sel.get('reasons')})", bid)], held, measured, log)
            ch = sel["selected"][0]
            log["chosen"] = dict(cand_idx=ch["cand_idx"], col_mm=ch["col_mm"], place_check=ch.get("place_check"))

            # approach motion
            self._call(cmd="open_gripper", width_m=open_w if topo == "grasp" else 0.005)
            if (pre.get("transport") or {}).get("clearance") == "high":
                T = np.asarray(self._call(cmd="state_public")["tcp"], float)
                T[2, 3] = max(T[2, 3], self.table_z + HIGH_CLEARANCE_Z)
                self._call(cmd="move_linear", T=T.tolist(), seconds=0.8)
            # the path to the over pose never needs to touch the target: plan it against the whole scene. When the
            # over pose's straight descent is blocked (something overhead), plan to the pre-contact pose directly
            via_over = ch.get("via_over", True)
            log["chosen"]["via_over"] = via_over
            pp = self._call(cmd="plan_path", q_goal=ch["q_over"] if via_over else ch["q_pre"], open_w=open_w,
                            env_pts_w=env_w + tgt_w, avoid_pts_w=avoid_w)
            if not pp["ok"]:
                return BeatResult([fail_event(EventKind.PLAN_FAILED, "pre_contact", pp["detail"], bid)], held,
                                  measured, log)
            # each motion reports a blocked arm (System 0 受阻); "reached the contact pose" only when none did
            moves = [dict(cmd="exec_path", path=pp["path"], seconds=max(1.0, 0.5 * len(pp["path"])))]
            if via_over:
                moves.append(dict(cmd="move_joints", q=ch["q_pre"], seconds=0.5))
            moves.append(dict(cmd="move_linear", T=ch["T_con"], seconds=0.6, stop_force_n=6.0 if topo == "grasp" else 3.0))
            for req in moves:
                mv = self._call(**req)
                if not mv.get("ok", True):
                    log["blocked"] = {k: mv.get(k) for k in ("detail", "arm_contact_n", "arm_link", "audit_contact")}
                    log["blocked"]["motion"] = req["cmd"]
                    if held is None:
                        self._call(cmd="open_gripper", width_m=0.09)
                    self._retract(env_w, log)
                    return BeatResult([fail_event(EventKind.STUCK, "pre_contact",
                                                  f"{mv.get('detail')} on the way to the contact pose", bid)],
                                      held, measured, log)
            T_contact = self._call(cmd="state_public")["tcp"]      # same instant as obj_w: object not moved yet
            events.append(success_event("pre_contact", "reached the contact pose", bid))

            if topo == "grasp":
                g = self._call(cmd="grip", f_target=plan.f_init_n, f_cap=plan.f_cap_n)
                # a pull drags what it holds along its support or joint (a drawer by its handle): nothing to lift or weigh
                pull = motion == "pull" and g.get("ok")
                lt = dict(ok=True) if pull else \
                    self._call(cmd="lift_test", dz=LIFT_TEST_DZ) if g.get("ok") else dict(ok=False)
                tr, hc = None, None
                if g.get("ok") and lt.get("ok") and not pull:
                    self._call(cmd="set_monitor", on=True, mu_est=plan.mu_est, slip_ratio=PH.SLIP_RATIO)
                    T = np.asarray(self._call(cmd="state_public")["tcp"], float)
                    T[2, 3] = max(T[2, 3] + 0.06, self.table_z + TRANSIT_Z)
                    tr = self._call(cmd="move_linear", T=T.tolist(), seconds=0.9)
                    if tr.get("ok"):          # object clear of its support: measure the load, converge the force
                        hc = self._call(cmd="converge_hold", mu_est=plan.mu_est, a_max=plan.a_max,
                                        safety_k=PH.SAFETY_K, f_min=PH.F_MIN_N,
                                        converge=cfg.force_control and cfg.relax_grip)
                hold = hc if hc is not None else lt
                ev = success_event("contacting", "holding it for the pull", bid) if pull else \
                    verify_hold(g, lt, tr, bid, hold=hc)
                log["grip"] = {k: g.get(k) for k in ("f_meas", "f_target", "reached", "detail")}
                log["lift_test"] = {k: lt.get(k) for k in ("f_after_lift", "follow_slip_mm", "follow_rot_deg",
                                                           "lifted_mm", "adjust", "detail")}
                log["hold"] = None if hc is None else {k: hc.get(k) for k in (
                    "f_final", "load_n", "mass_kg", "shear_ratio", "hold_slip_mm", "hold_rot_deg", "need_n", "over_cap",
                    "converged", "adjust", "raises", "lowers", "detail")}
                if ev.failed:
                    if ev.kind == EventKind.NO_CONTACT:
                        self._abort_grasp(ch["T_pre"], env_w, log)
                    else:
                        self._call(cmd="open_gripper", width_m=0.09)
                        self._retract(env_w, log)
                    return BeatResult(events + [ev], None, measured, log)
                events.append(ev)
                mismatch, detail = False, ""
                if not pull:
                    measured.update(mass_g=round(1000 * hold["mass_kg"], 1), grip_force_n=hold.get("f_final"),
                                    shear_ratio=hold.get("shear_ratio"),
                                    force_raises=(lt.get("raises") or 0) + (hold.get("raises") or 0) * (hold is not lt),
                                    force_lowers=hold.get("lowers"), calibration=PH.calibration(plan, hold))
                    mismatch, detail = PH.check_estimate(plan, hold)
                if mismatch and cfg.force_control:
                    events.append(Event(EventKind.PHYSICS_MISMATCH, "contacting", detail, bid))
                hg = held_geometry(obj_w, T_contact)
                held = Held(target_object=pre["target_object"], geometry=hg, plan=plan, src_bbox=list(pre["bbox_2d"]),
                            ref_depth=obs.depth, cluster_t=cluster)

        # ---------------- post_contact
        if motion == "place":
            pr = self._call(cmd="place_strict", target_xy=place_spec["target_xy"],
                            target_top_w=place_spec["target_top_w"], entry_vec=place_spec["entry_vec"],
                            holding=holding, held=held.geometry, env_pts_w=env_w, mu_est=held.plan.mu_est,
                            slip_ratio=PH.SLIP_RATIO, lateral_tol_mm=cfg.lateral_tol_mm,
                            relation=post["target"].get("relation", "in"))
            self._call(cmd="set_monitor", on=False)
            log["place"] = {k: v for k, v in pr.items() if k not in ("trace",)}
            if not pr.get("ok"):
                ev = verify_place(None, None, held.src_bbox, post["target"]["bbox_2d"], pr, bid)
                still = held if pr.get("event") in ("stuck", "not_reached", "unsatisfiable", "plan_failed") else None
                if still is None:
                    self._call(cmd="open_gripper", width_m=0.09)
                    self._retract(env_w, log)
                return BeatResult(events + [ev], still, measured, log)
            self._retract(env_w, log)
            if cfg.verify_vision and held.ref_depth is not None:
                after = observe(self.sim, f"verify_b{bid}", self.table_z)
                pred_t = None
                hp = (held.geometry or {}).get("held_pts_tcp")
                if pr.get("T_release") is not None and hp is not None and len(hp):
                    T_rel = np.asarray(pr["T_release"], float)
                    P = np.asarray(hp, float) @ T_rel[:3, :3].T + T_rel[:3, 3]
                    P[:, 2] -= self.table_z
                    pred_t = P
                ev = verify_place(held.ref_depth, after.depth, held.src_bbox, post["target"]["bbox_2d"], pr, bid,
                                  obj_pts_t=pred_t, cam=dict(K=after.K, T_t_cam=after.T_t_cam, Pw=after.Pw))
            else:
                ev = success_event("verify", f"seated by {pr.get('seated_by')}; vision check off", bid, verified=False)
            return BeatResult(events + [ev], None, measured, log)

        if motion == "lift":
            if held is None:
                return BeatResult(events + [fail_event(EventKind.NO_CONTACT, "post_contact", "nothing held", bid)],
                                  None, measured, log)
            ev = verify_holding(self._call(cmd="tactile"), bid)
            return BeatResult(events + [ev], None if ev.failed else held, measured, log)

        if motion == "release":
            self._call(cmd="open_gripper", width_m=0.09)
            T = np.asarray(self._call(cmd="state_public")["tcp"], float)
            T[2, 3] += 0.05
            self._call(cmd="move_linear", T=T.tolist(), seconds=0.5)
            ev = verify_release(self._call(cmd="tactile"), bid)
            self._retract(env_w, log)
            return BeatResult(events + [ev], None, measured, log)

        if motion in ("push", "pull"):
            d = np.asarray(dirs[post["direction"]], float)
            dist = DISTANCE_M[post.get("distance") or "medium"]
            if post.get("terminate") == "resistance_rise":
                dist *= 1.6          # the end stop ends this push; the distance word is a prior, this a safety bound
            contact = "pads" if topo in ("grasp", "keep") else "tip"
            pr = self._call(cmd="push_strict", d_push=d.tolist(), max_dist_m=dist, f_stop_n=PUSH_STOP_N,
                            contact=contact, terminate=post.get("terminate", "none"))
            log["push"] = pr
            if contact == "pads":
                self._call(cmd="open_gripper", width_m=0.09)
            T = np.asarray(self._call(cmd="state_public")["tcp"], float)
            T[:3, 3] -= 0.04 * d / max(float(np.linalg.norm(d)), 1e-9)      # back off from the contact
            self._call(cmd="move_linear", T=T.tolist(), seconds=0.4)
            self._retract(env_w, log)
            ref = obs.depth if held is None else held.ref_depth
            after = observe(self.sim, f"verify_b{bid}", self.table_z) if cfg.verify_vision else None
            ev = verify_push(pr, ref, None if after is None else after.depth, pre["bbox_2d"],
                             post.get("terminate", "none"), dist, bid, tactile_goal=con.get("tactile_goal", "sliding_contact"))
            return BeatResult(events + [ev], None, measured, log)

        if motion == "press":
            pr = self._call(cmd="press", f_stop_n=PRESS_STOP_N, max_dist_m=0.06)
            log["press"] = pr
            self._retract(env_w, log)
            return BeatResult(events + [verify_press(pr, bid)], None, measured, log)

        return BeatResult(events + [fail_event(EventKind.INVALID_PLAN, "post_contact", f"unknown motion {motion}", bid)],
                          held, measured, log)

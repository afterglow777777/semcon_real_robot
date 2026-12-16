"""Post-condition verification: tactile first, vision only at beat boundaries (two captures from the photo pose).

Contract (design doc 每段的后验验证): the beat names the physical event it expects (postcondition, terminate,
tactile_goal); each check looks for the sensor evidence of exactly that event and answers satisfied, not satisfied
or not observable. "Not observable" is reported as a success marked verified=False (rendered "unverified" in the
history), never as a verified success:

  holding            two-pad contact and a stable lift test (incipient slip below the threshold) at a reached force
  placed_in_region   seated by a force event; after release something arrived (came closer than in the photo
                     before the grasp) around where the proprioceptive release pose and the held shape put the object,
                     and the arrival's centre lies within place_arrival_tol_m of the predicted centre (in-hand motion
                     while seating is normal, so the rigid prediction is a neighbourhood, not a pose). Nothing arrived
                     although the region is in clear view -> not reached; region hidden -> not observable
  displaced          contact for enough of the push; the terminate event the beat predicted actually occurred
                     (resistance_rise needs a resistance stop after travel, displacement_reached the distance)
  pressed            the force threshold was reached
  contact_released   no pad contact after opening and backing off

Thresholds live in VERIFY_DEFAULTS. Per the design doc they are calibrated on the dev split only (libero_10) and
frozen for the locked test split; every check returns its raw measurements so calibration can be redone offline.
"""
from __future__ import annotations

import numpy as np

from semcon.events import Event, EventKind, fail_event, success_event
from semcon.perception import depth_change, project_points

VERIFY_DEFAULTS = dict(
    place_target_closer=0.03,     # fraction of target-box pixels that came closer (something new arrived)
    place_min_pixels=60,          # fewer valid pixels -> target not observable -> unverified success
    place_source_farther=0.15,    # fraction of source-box pixels that went farther (object left)
    push_changed=0.05,            # fraction of pixels in the pushed object's box that changed
    push_min_travel_frac=0.6,     # displacement_reached needs this fraction of the commanded distance
    push_min_contact_frac=0.5,    # fraction of push steps with contact
    resistance_min_travel_m=0.02,
    place_depth_tol_m=0.02,       # an object point is "seen" when the depth there is within this of its prediction
    place_window_px=25,           # margin around the predicted object's pixels
    place_min_arrival_px=30,      # pixels that came closer around the prediction: something arrived
    place_min_valid_px=80,        # fewer valid depth pixels in the window -> not observable
    place_arrival_tol_m=0.06,     # arrival centre vs predicted centre (table plane)
)


def verify_hold(grip: dict, lift: dict, transport: dict | None, beat_id: int, hold: dict | None = None) -> Event:
    """Grip reached its force, the object followed the trial lift, transport kept it, and the static hold at transit
    height is slip-free (design doc: 闭合时双指有接触；提离后持续承载；物体随夹爪移动)."""
    if not grip.get("ok"):
        return fail_event(EventKind.NO_CONTACT, "contacting", grip.get("detail", "no two-pad contact"), beat_id)
    if not lift.get("ok"):
        kind = EventKind.STUCK if lift.get("event") == "stuck" else EventKind.SLIP
        return fail_event(kind, "contacting", lift.get("detail", "slipped in the lift test"), beat_id)
    if transport is not None and not transport.get("ok"):
        return fail_event(EventKind.SLIP, "post_contact", transport.get("detail", "slipped while lifting"), beat_id)
    if hold is not None and not hold.get("ok"):
        return fail_event(EventKind.SLIP, "contacting", hold.get("detail", "micro-slip in the static hold"), beat_id)
    h = hold or lift
    return success_event("contacting", f"stable two-pad hold at {h.get('f_final', h.get('f_after_lift')) or 0:.1f} N",
                         beat_id, load_n=h.get("load_n"), shear_ratio=h.get("shear_ratio"))


def object_seen(depth_after: np.ndarray, obj_pts_t: np.ndarray, K: dict, T_t_cam: np.ndarray,
                tol: float) -> dict:
    """Predicted object points (table frame) against the depth image: seen (depth within tol), empty (the camera
    sees past the point: nothing there), occluded (something in front)."""
    uv, z = project_points(obj_pts_t, K, T_t_cam)
    H, W = depth_after.shape
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    d, zp = depth_after[v, u], z[ok]
    valid = (d > 0.15) & (d < 2.2)
    seen = valid & (np.abs(d - zp) <= tol)
    empty = valid & (d > zp + tol)
    occl = valid & (d < zp - tol)
    return dict(n_pred=int(len(obj_pts_t)), n_in_view=int(ok.sum()), seen=int(seen.sum()), empty=int(empty.sum()),
                occluded=int(occl.sum()))


def verify_place(depth_before, depth_after, src_bbox, target_bbox, place: dict, beat_id: int,
                 obj_pts_t: np.ndarray | None = None, cam: dict | None = None, cfg: dict = VERIFY_DEFAULTS) -> Event:
    if not place.get("ok"):
        kind = {"unsatisfiable": EventKind.UNSATISFIABLE, "plan_failed": EventKind.PLAN_FAILED,
                "slip": EventKind.SLIP, "stuck": EventKind.STUCK, "not_reached": EventKind.NOT_REACHED}.get(
            place.get("event"), EventKind.NOT_REACHED)
        return fail_event(kind, "post_contact", place.get("detail", ""), beat_id,
                          **{k: place.get(k) for k in ("lateral_err_mm", "seated_by") if k in place})
    data = dict(seated_by=place.get("seated_by"), lateral_err_mm=place.get("lateral_err_mm"))
    if depth_before is not None and depth_after is not None:
        data.update(target=depth_change(depth_before, depth_after, target_bbox),
                    source=depth_change(depth_before, depth_after, src_bbox))
    if depth_before is None or depth_after is None or obj_pts_t is None or cam is None or len(obj_pts_t) == 0:
        return success_event("verify", "released at the place pose; no prediction to check (unverified)", beat_id,
                             verified=False, **data)
    P = np.asarray(obj_pts_t, float)
    uv, z = project_points(P, cam["K"], cam["T_t_cam"])
    H, W = depth_after.shape
    m = cfg["place_window_px"]
    c0, r0 = (int(np.clip(v, 0, n - 1)) for v, n in zip(uv.min(0) - m, (W, H)))
    c1, r1 = (int(np.clip(v, 1, n)) for v, n in zip(uv.max(0) + m + 1, (W, H)))
    a, b = depth_before[r0:r1, c0:c1], depth_after[r0:r1, c0:c1]
    valid = (a > 0.15) & (a < 2.2) & (b > 0.15) & (b < 2.2)
    arrived = valid & (b - a < -0.008)
    data["window"] = dict(px=[c0, r0, c1, r1], valid=int(valid.sum()), arrived=int(arrived.sum()))
    seen = object_seen(depth_after, P, cam["K"], cam["T_t_cam"], cfg["place_depth_tol_m"])
    data["seen"] = seen
    if valid.sum() < cfg["place_min_valid_px"]:
        return success_event("verify", "released at the place pose; no depth around it (unverified)", beat_id,
                             verified=False, **data)
    if arrived.sum() >= cfg["place_min_arrival_px"]:
        pts = cam["Pw"][r0:r1, c0:c1][arrived]
        off = float(np.linalg.norm(np.median(pts[:, :2], 0) - P[:, :2].mean(0)))
        data["arrival_offset_mm"] = round(1000 * off, 1)
        if off <= cfg["place_arrival_tol_m"]:
            return success_event("verify", "object seen where it was released", beat_id, verified=True, **data)
        return fail_event(EventKind.NOT_REACHED, "verify",
                          f"the object came to rest {1000 * off:.0f} mm from where it was released", beat_id, **data)
    if seen["occluded"] > seen["seen"] + seen["empty"]:
        return success_event("verify", "released at the place pose; the spot is hidden from the camera (unverified)",
                             beat_id, verified=False, **data)
    return fail_event(EventKind.NOT_REACHED, "verify", "nothing arrived where the object was released", beat_id, **data)


def verify_push(push: dict, depth_before, depth_after, bbox, terminate: str, dist_m: float, beat_id: int,
                tactile_goal: str = "sliding_contact", cfg: dict = VERIFY_DEFAULTS) -> Event:
    if not push.get("ok"):
        return fail_event(EventKind.PLAN_FAILED, "post_contact", push.get("detail", ""), beat_id)
    data = dict(push=push)
    if push.get("stopped_by") == "lost_grasp":
        return fail_event(EventKind.SLIP, "post_contact", "lost the grasp while pulling", beat_id, **data)
    if push.get("stopped_by") == "arm_blocked":                # System 0 受阻: a link other than the fingers hit
        return fail_event(EventKind.STUCK, "post_contact",
                          f"the arm is blocked during the push ({push.get('arm_contact_n')} N on "
                          f"{push.get('arm_link')})", beat_id, **data)
    if push.get("contact_frac", 0.0) < cfg["push_min_contact_frac"]:
        return fail_event(EventKind.NO_CONTACT, "post_contact",
                          f"contact in only {100 * push.get('contact_frac', 0):.0f}% of the push", beat_id, **data)
    travel = push.get("travel_mm", 0.0) / 1000.0
    if terminate == "resistance_rise" or tactile_goal == "stop_on_resistance":
        # the predicted event is the end stop: displacement followed by a resistance rise
        if push.get("stopped_by") != "resistance":
            return fail_event(EventKind.NOT_REACHED, "post_contact",
                              f"no resistance rise after {1000 * travel:.0f} mm (the predicted end stop never came)",
                              beat_id, **data)
        moved = travel >= cfg["resistance_min_travel_m"]
    else:
        if push.get("stopped_by") == "resistance" and travel < cfg["push_min_travel_frac"] * dist_m:
            return fail_event(EventKind.STUCK, "post_contact", f"blocked after {1000 * travel:.0f} mm", beat_id, **data)
        moved = travel >= cfg["push_min_travel_frac"] * dist_m
    if not moved:
        return fail_event(EventKind.NOT_REACHED, "post_contact", f"moved only {1000 * travel:.0f} mm", beat_id, **data)
    if depth_before is not None and depth_after is not None:
        ch = depth_change(depth_before, depth_after, bbox)
        data["vision"] = ch
        if ch["n"] >= 60 and ch["closer"] + ch["farther"] < cfg["push_changed"]:
            return fail_event(EventKind.NOT_REACHED, "verify", "the pushed object did not visibly move", beat_id, **data)
    return success_event("verify", f"displaced {1000 * travel:.0f} mm", beat_id, **data)


def verify_press(press: dict, beat_id: int) -> Event:
    if press.get("pressed"):
        return success_event("verify", f"pressed to {press.get('force_n')} N", beat_id)
    return fail_event(EventKind.NO_CONTACT, "post_contact", "force threshold never reached", beat_id)


def verify_holding(tactile: dict, beat_id: int, phase: str = "verify") -> Event:
    if tactile.get("contact_both"):
        return success_event(phase, "two-pad contact holds", beat_id, tactile={k: tactile.get(k) for k in
                                                                              ("pad1_n", "pad2_n", "width_mm")})
    return fail_event(EventKind.SLIP, phase, "the object is no longer between the pads", beat_id,
                      tactile={k: tactile.get(k) for k in ("pad1_n", "pad2_n", "width_mm")})


def verify_release(tactile: dict, beat_id: int) -> Event:
    if not tactile.get("contact_any"):
        return success_event("verify", "pads released", beat_id)
    return fail_event(EventKind.STUCK, "verify", "a pad is still in contact after opening", beat_id,
                      tactile={k: tactile.get(k) for k in ("pad1_n", "pad2_n", "width_mm")})

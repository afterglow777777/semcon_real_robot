"""V22g grounding and V3 assembly, adapted to the real workspace SAM masks."""

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from .tracking import repeated, select_other
from .guard import PLACE, norm, matches, query, evidence, occupancy, normalize_item
from .proposals import Candidates, PROMPT_FULL, placement, resolve_constraints, extent
from .spatial import GeometryNA, need, pixels, unit, valid
from .trajectory import trajectory_runtime

_ground_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gemini-ground")

# version_g: whole-image fallbacks used by the native 30B (LoRA off).
LOCATE = """Locate the named object in the image. Return JSON only {"box":[left,top,right,bottom]} with integers in 0..1000, origin top left, a tight box around that single object. Return {"box":null} if it is not visible. No prose."""
RELEASE = """Image 1 is the scene. Give the release point for the requested placement. Return JSON only {"point":[x,y],"enter":[right,forward,up]}. point: integer position in 0..1000 (origin top left) on the visible floor or support inside the destination where the object should end; for an opening that faces the camera use the centre of the visible opening. enter: unit direction in which the object moves into the destination at the end, [0,0,-1] for an opening on top, [0,1,0] for an opening that faces the camera (forward is away from the camera). If the destination is not visible return {"error":"reason"}. No prose."""


def locate(model, sc, name):
    box = model.ask(LOCATE, str(name), [sc.obs.rgb], native=True, limit=60).get("box")
    need(isinstance(box, list) and len(box) == 4, f"{name} not visible")
    return box


def release_point(model, sc, q):
    spec = dict(
        object=q["move_object"],
        destination=q["destination"],
        relation=q["motion_kind"],
        goal=q.get("until", ""),
        direction_hint=q.get("direction_hint"),
    )
    return model.ask(RELEASE, json.dumps(spec), [sc.obs.rgb], native=True, limit=80)


def destination(model, sc, q, item):
    """Placement with no target: free table space for table words, else locate the destination on the
    whole image (same "none of these" fallback as for the source)."""
    if item.get("target") is not None:
        return
    if not q.get("anchor") and set(norm(q["destination"])) & {"table", "tabletop", "desk", "space"}:
        item.setdefault("trajectory", {}).setdefault("free_box", [0, 0, 1000, 1000])
        return
    item["target"] = locate(model, sc, q.get("anchor") or q["destination"])
    item["target_located"] = True


def resolve(sc, c, v, what):
    """Require a measured mask even for a whole-frame fallback box."""
    b, m = c.get(v)
    if c.number(v) is None:
        m = m & np.asarray(sc.mask(dict(box=b, numbers=[]), what), bool)
    need(m.sum() >= 50, f"{what}: insufficient SAM and depth overlap")
    return b, m


def ground(model, sc, bs, task, feedback, records, step, folder):
    qs = [query(b, task) for b in bs]
    if not hasattr(sc, "catalog"):
        c = Candidates(sc.obs, sc.masks)
        sheet = c.gallery()
        sheet.save(folder / f"candidates_{step['n']:02d}.jpg")
        sc.catalog = c, sheet
    c, sheet = sc.catalog
    step.update(queries=qs, candidates=[e[2] for e in c.entries],
                sam_numbers=[e[1] for e in c.entries], table_offset=c.z,
                candidate_sources=["sam" if e[1] is not None else "depth" for e in c.entries])
    items = []
    step["ground"] = dict(items=items)
    def ground_one(q):
        if c.entries and q["motion_kind"] in PLACE and not q.get("grasp_part") and not any(
            part in q["destination"].lower() for part in ("compartment", "opening", "slot", "interior")
        ):
            prompt = """Choose exactly ONE source and ONE target from the numbered crop gallery in image 2. Image 1 is the original whole scene. Read labels carefully. Return a single JSON object {"source":integer,"target":integer,"constraints":{"s0":integer}}. Values are gallery IDs, never pixel coordinates. Include every constraint key. Use the container ID for its rim. Use null for a held source or empty table. A target is the reference object for relative placement. If no crop shows the requested object ALONE (it is missing, or its crop also contains other objects), give a tight box [left,top,right,bottom] in 0..1000 of IMAGE 1 for it instead of an ID. No prose."""
            spec = dict(
                source=q["move_object"] if q["contact"] != "keep" else "held",
                target=q.get("anchor") or q["destination"],
                constraints=q["constraints"],
                relation=q.get("relation") or q["motion_kind"],
            )
            if records:
                spec["already_placed"] = [r["expected"] for r in records if r["verified"]]
            if feedback:
                spec["feedback"] = feedback[-250:]
            if q["motion_kind"] == "place_inside" and not q.get("anchor"):
                spec["target"] = q["destination"] + " (whole container, not any contents)"
            previous = repeated(q, records)
            if previous:
                result = select_other(model, c, previous[-1], q, sheet, step)
            else:
                result = model.ask(prompt, json.dumps(spec), [sc.obs.rgb, sheet], native=True, limit=180)
            need("error" not in result and ("items" not in result or len(result["items"]) == 1),
                 "unresolved or ambiguous gallery answer")
            item = result["items"][0] if "items" in result else result
            item = normalize_item(item)
            need("error" not in item and ("source" in item or "target" in item), "missing gallery answer")
            area = item.get("free_box") or (item.get("trajectory") or {}).get("free_box")
            item["trajectory"] = dict(kind="to_point", enter=[0, 0, -1])
            if area:
                item["trajectory"]["free_box"] = area
            if q["contact"] != "keep":
                if item.get("source") is None:
                    # "None of these": locate the source on the whole image instead.
                    item["source"] = locate(model, sc, q["move_object"])
                    item["source_located"] = True
                item["source_crop"] = c.get(item["source"])[0]
            destination(model, sc, q, item)
        else:
            g = model.ask(
                PROMPT_FULL,
                json.dumps(dict(query=q, feedback=feedback[-300:])),
                [sc.obs.rgb],
                native=True,
                limit=360,
            )
            need(len(g.get("items") or []) == 1, "grounding count mismatch")
            item = normalize_item(g["items"][0])
            refs = [item.get("source"), item.get("target"), *(item.get("constraints") or {}).values()]
            need(not any(type(v) is int for v in refs), "whole-image grounding must return boxes, not IDs")
            if q["contact"] != "keep" and item.get("source") is None:
                item["source"] = locate(model, sc, q["move_object"])
                item["source_located"] = True
            item["whole_image"] = True
            if q["motion_kind"] in PLACE:
                destination(model, sc, q, item)
        return item

    # Independent cloud requests share immutable evidence. Preserve arm order
    # and keep mask creation, association and spatial validation on one thread.
    if (len(qs) == 2 and getattr(model, "parallel_grounding", False) is True
            and not any(repeated(q, records) for q in qs)):
        jobs = [_ground_pool.submit(ground_one, q) for q in qs]
        try:
            items.extend(f.result() for f in jobs)
        finally:
            for f in jobs:
                if not f.cancel():
                    f.exception()
    else:
        items.extend(ground_one(q) for q in qs)
    for q in qs:
        q["occupied_xy"] = [
            r["zone"][:2]
            for r in records
            if r["verified"]
            and r.get("zone")
            and matches(r["expected"].get("reference", ""), q["destination"])
        ]
    g = step["ground"]
    return qs, c, g["items"]


def assemble(sc, bs, qs, c, items, cfg, held, step, shared, records, preview=False, fallback=None, *,
             dual_arm=False, arm_bases_xy=None, forced_arm=None):
    out = []
    step["geometry"] = []
    prev_radius = None
    in_phase_zones: list[tuple[str, list[float], float]] = []
    hands_dict = held if isinstance(held, dict) else {}

    # Pre-check source 3D reachability so dual-arm mode never assigns a far-right object (>0.48 m) to the left arm
    # or crosses arms when uncrossing strictly improves both arms' kinematic reach.
    if dual_arm and arm_bases_xy and not forced_arm:
        src_centers: list[np.ndarray | None] = []
        for b_pre, g_pre in zip(bs, items, strict=True):
            if b_pre["contact"] != "keep" and g_pre.get("source") is not None:
                try:
                    _, sm_pre = resolve(sc, c, g_pre["source"], "source")
                    pts_pre = sc.points(sm_pre, "source")
                    src_centers.append(np.median(pts_pre[:, :2], axis=0))
                except Exception:  # noqa: BLE001
                    src_centers.append(None)
            else:
                src_centers.append(None)

        def _r_base(arm_name: str, xy: np.ndarray) -> float:
            bxy = np.asarray(arm_bases_xy[arm_name], float)[:2]
            return float(np.linalg.norm(xy - bxy))

        if (
            len(bs) == 2
            and all(x is not None for x in src_centers)
            and all(b_i.get("coordination", "independent") == "independent" and b_i["contact"] != "keep" for b_i in bs)
            and bs[0].get("arm") in ("left", "right")
            and bs[1].get("arm") in ("left", "right")
            and bs[0].get("arm") != bs[1].get("arm")
            and not any(hands_dict.values())
        ):
            a0, a1 = bs[0]["arm"], bs[1]["arm"]
            cur_max = max(_r_base(a0, src_centers[0]), _r_base(a1, src_centers[1]))
            swp_max = max(_r_base(a1, src_centers[0]), _r_base(a0, src_centers[1]))
            cur_sum = _r_base(a0, src_centers[0]) + _r_base(a1, src_centers[1])
            swp_sum = _r_base(a1, src_centers[0]) + _r_base(a0, src_centers[1])
            if swp_max + 0.025 < cur_max or swp_sum + 0.04 < cur_sum:
                bs[0]["arm"], bs[1]["arm"] = a1, a0
                step["swapped_crossed_arms"] = True
        elif (
            len(bs) == 1
            and src_centers[0] is not None
            and bs[0].get("coordination", "independent") == "independent"
            and bs[0]["contact"] != "keep"
            and bs[0].get("arm") in ("left", "right")
        ):
            cur_a = bs[0]["arm"]
            alt_a = "right" if cur_a == "left" else "left"
            if not hands_dict.get(alt_a) and _r_base(cur_a, src_centers[0]) > 0.465 and _r_base(alt_a, src_centers[0]) < _r_base(cur_a, src_centers[0]) - 0.035:
                bs[0]["arm"] = alt_a
                step["rerouted_arm"] = dict(from_arm=cur_a, to_arm=alt_a, object=bs[0]["object"], reason="source_reach")

    phase_arms = {b_i.get("arm") for b_i in bs}
    for b, q, g in zip(bs, qs, items, strict=True):
        q["arm"] = b.get("arm")
        detail = {"constraints": []}
        step["geometry"].append(detail)
        notes = detail["notes"] = []
        obj = b["object"]
        src = region = None
        numbers = []
        if b["contact"] != "keep":
            src, sm = resolve(sc, c, g["source"], "source")
            need(src[2] - src[0] < sc.obs.rgb.shape[1] * 0.58, "source too broad")
            pts = sc.points(sm, "source")
            # V3 prefers numbers. Use the exact mask whose size and clearance we measured.
            number = c.number(g["source"])
            if number is None:
                sc.masks.append(sm)
                number = len(sc.masks)
            numbers = [number]
            for rec in records:
                # Reusing a previously moved object for a *different* goal is legal
                # (e.g. put it in a box and then take it back out).
                if (rec.get("zone") and rec["verified"] and matches(rec["expected"].get("object"), obj)
                        and matches(rec["expected"].get("reference"), q["destination"])):
                    x, y, z, r = rec["zone"]
                    overlap = np.mean((pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2 < r * r)
                    need(overlap < 0.15, "already placed instance overlaps source, locate a different one")
            if g.get("region_box") or g.get("part_px"):
                rb = g.get("part_px") or pixels(sc.obs, g["region_box"], 4)
                x, y, X, Y = rb
                need(sm[y:Y, x:X].sum() >= 12, "region misses source, refine part or candidate")
                region = dict(name=b.get("region"), box=rb)
            elif b.get("region"):
                raise ValueError("localize the exact requested contact part")
        elif held is not None:
            grip = held.get(b["arm"]) if isinstance(held, dict) else held
            need(grip is not None, "no grasp for keep")
            pts = grip.now(sc.obs)
        else:
            pts = None
        if pts is not None:
            lo, hi = extent(pts)
            span_xy = (hi - lo)[:2]
            if len(pts) >= 12:
                try:
                    import cv2
                    xy_sub = pts[
                        (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]),
                        :2,
                    ].astype(np.float32)
                    if len(xy_sub) >= 12:
                        _, (ow, oh), _ = cv2.minAreaRect(xy_sub)
                        if min(ow, oh) > 1e-4:
                            # Placement IK searches all 24 yaw angles, so elongated objects align with openings.
                            span_xy = np.array([ow, oh], dtype=float)
                except Exception:  # noqa: BLE001
                    pass
            d_max, d_min = float(np.max(span_xy)), float(np.min(span_xy))
            eff_diam = 0.65 * d_max + 0.35 * d_min if d_min > 0 else d_max
            prev_radius = float(np.clip(eff_diam * 0.5, 0.018, 0.16))
        radius = prev_radius or cfg["radius_m"]
        detail["radius"] = radius
        t = g["trajectory"]
        place = q["motion_kind"] in PLACE
        tgt = tm = None
        if place:
            need(t["kind"] == "to_point", "placement needs to_point")
            if g.get("target") is not None:
                tgt, tm = resolve(sc, c, g["target"], "target")
                need(src != tgt, "source equals destination")
            detail["target"] = tgt
        elif q["motion_kind"] in ("open", "close"):
            need(t["kind"] in ("line", "turn"), "joint motion requires line or turn")
        sides = resolve_constraints(sc, c, q, g, src, tgt, tm, detail["constraints"])
        avoid = [x["box"] for rr in sides.values() for x in rr]
        request = dict(
            object=dict(name=obj, numbers=numbers, box=src),
            region=region,
            contact=b["contact"],
            touch=dict(cfg["touch"]),
            **sides,
        )
        if place:
            peer_zones = [(xy, r) for dst, xy, r in in_phase_zones if matches(dst, q["destination"])] if dual_arm else []
            q["peer_zones"] = peer_zones
            if peer_zones:
                q["occupied_xy"] = list(q.get("occupied_xy") or []) + [xy for xy, _ in peer_zones]
            q["shared"] = bool(shared or peer_zones or (dual_arm and sum(1 for qb in qs if matches(qb["destination"], q["destination"])) > 1))
            if arm_bases_xy and b.get("arm") in arm_bases_xy:
                q["arm_base_xy"] = arm_bases_xy[b["arm"]]
            try:
                try:
                    point, shift = placement(sc, c, q, g, tgt, tm, radius, avoid, detail)
                except ValueError as slot_exc:
                    # 1. If only one arm is active and its reachable side of the container is already full while the
                    # opposite arm can comfortably reach both the object and an open slot in the container, reroute!
                    cur_a = b.get("arm")
                    alt_a = "right" if cur_a == "left" else ("left" if cur_a == "right" else None)
                    rerouted = False
                    if (
                        dual_arm
                        and arm_bases_xy
                        and not forced_arm
                        and alt_a in arm_bases_xy
                        and alt_a not in phase_arms
                        and not hands_dict.get(alt_a)
                        and b.get("coordination", "independent") == "independent"
                        and b["contact"] != "keep"
                        and pts is not None
                        and ("free slot" in str(slot_exc) or "unoccupied slot" in str(slot_exc))
                    ):
                        r_alt_src = float(np.linalg.norm(np.median(pts[:, :2], axis=0) - np.asarray(arm_bases_xy[alt_a], float)[:2]))
                        if r_alt_src <= 0.475:
                            q_alt = dict(q, arm=alt_a, arm_base_xy=arm_bases_xy[alt_a])
                            detail_alt = {"constraints": detail["constraints"], "notes": [], "radius": radius, "target": tgt}
                            try:
                                point, shift = placement(sc, c, q_alt, g, tgt, tm, radius, avoid, detail_alt)
                                detail.clear()
                                detail.update(detail_alt)
                                phase_arms.discard(cur_a)
                                phase_arms.add(alt_a)
                                b["arm"] = q["arm"] = alt_a
                                q["arm_base_xy"] = arm_bases_xy[alt_a]
                                step["rerouted_arm"] = dict(from_arm=cur_a, to_arm=alt_a, object=obj, reason="destination_reach")
                                rerouted = True
                            except ValueError:
                                pass
                    if not rerouted:
                        # 2. System-level graceful deferral: when two independent arms target the same small/half-open
                        # container in one phase and arm 1 already claimed the only available slot, execute arm 1 now
                        # and defer arm 2 to the next observation phase instead of aborting the whole phase.
                        if (
                            dual_arm
                            and peer_zones
                            and out
                            and b.get("coordination", "independent") == "independent"
                            and b["contact"] != "keep"
                            and ("free slot" in str(slot_exc) or "unoccupied slot" in str(slot_exc))
                        ):
                            step["deferred_peer_arm"] = dict(arm=b.get("arm"), object=obj, reason=str(slot_exc))
                            step["geometry"].pop()
                            continue
                        raise
                if detail.get("zone"):
                    eff_r = max(float(radius), float(detail["zone"][3]))
                    in_phase_zones.append((q["destination"], list(detail["zone"][:2]), eff_r))
                traj = dict(
                    kind="to_point",
                    point=point,
                    shift_cm=shift,
                    enter=unit(t.get("enter", [0, 0, -1])).tolist(),
                    orient=None,
                )
                if t.get("orient"):
                    traj["orient"] = dict(
                        end=pixels(sc.obs, t["orient"]["end"]), toward=unit(t["orient"]["toward"]).tolist()
                    )
            except GeometryNA as e:
                # The server can preview a native release point for side openings.
                # Do not execute unverified geometry on hardware.
                need(preview, f"{e}. Cannot verify the release geometry for real motion.")
                need(fallback is not None or t.get("point") is not None, str(e))
                pe = t if t.get("point") is not None else fallback(q)
                need(pe.get("point") is not None, f"{e}; native release point unresolved: {pe.get('error', '')}")
                point = pixels(sc.obs, pe["point"])
                need(valid(sc.obs)[point[1], point[0]], "release point has no measured workspace depth")
                # The fallback is unverified, not unchecked: it must point at the destination and, for an
                # insertion, end below the destination's top (T9 put a mug on the microwave roof, T5 a book
                # on the table in front of the caddy, both confirmed by the Inspector).
                if tgt is not None:
                    pad = 0.02 * sc.obs.Pw.shape[1]
                    need(
                        tgt[0] - pad <= point[0] <= tgt[2] + pad and tgt[1] - pad <= point[1] <= tgt[3] + pad,
                        f"{e}; native release point lies outside the {q['destination']}",
                    )
                    if q["motion_kind"] in ("place_inside", "insert"):
                        zs = sc.obs.Pw[np.asarray(tm, bool) & valid(sc.obs)][:, 2]
                        need(
                            len(zs) > 50 and sc.obs.Pw[point[1], point[0], 2] < np.quantile(zs, 0.95) - 0.03,
                            f"{e}; native release point is on top of the {q['destination']}, not inside it",
                        )
                try:
                    enter = unit(pe.get("enter") or [0, 0, -1]).tolist()
                except ValueError:
                    enter = [0.0, 0.0, -1.0]
                detail.update(geometry_unverified=str(e), anchor_px=point, fallback_enter=enter)
                detail.pop("zone", None)
                traj = dict(kind="to_point", point=point, shift_cm=[0, 0, 0], enter=enter, orient=None)
        else:
            traj = trajectory_runtime(sc, t, b, cfg, avoid, notes)
        out.append(
            dict(
                arm=b.get("arm"),
                phase=b.get("phase"),
                why=b["motion"]["kind"] + " " + q["destination"],
                query=request,
                trajectory=traj,
                finish=b["finish"],
                expect=b.get("until", ""),
            )
        )
    return dict(seen="", task_status="in_progress", beats=out)


def update_records(records, obs, step, old, v, primary, idx: int = 0):
    qs = step["queries"]
    q0 = qs[idx]
    detail = step["geometry"][idx]
    trace = evidence(old, obs, q0, primary, v, detail)
    step["evidence"] = trace
    step.setdefault("evidence_list", []).append(trace)
    for r in records[:]:
        if r["verified"] and r["zone"] and occupancy(obs, r["zone"]) < max(20, r["count"] * 0.25):
            if not trace["reason"] and matches(r["expected"].get("object"), q0["move_object"]):
                records.remove(r)
            else:
                r["verified"] = False
    if not trace["reason"]:
        expect = q0["expected"]
        source = primary["query"]["object"]["box"]
        fields = dict(
            source_size=[source[2] - source[0], source[3] - source[1]] if source else None,
            verified=True,
            zone=detail.get("zone"),
            count=trace["zone_after"],
            target=detail.get("target"),
        )
        for r in records:
            if not r["verified"] and r["expected"] == expect:
                r.update(**fields)
                break
        else:
            records.append(dict(expected=expect, **fields))
    elif not any(r["expected"] == q0["expected"] and not r["verified"] for r in records):
        records.append(dict(expected=q0["expected"], verified=False, zone=None, count=0))
    step["records"] = json.loads(json.dumps(records))
    return trace["reason"]

"""Associate previously verified targets and distinguish another instance using current depth."""

from PIL import Image
from .guard import matches, norm, ref_value
from .spatial import need
import numpy as np


def iou(a, b):
    x, y, X, Y = a
    u, v, U, V = b
    intersection = max(0, min(X, U) - max(x, u)) * max(0, min(Y, V) - max(y, v))
    return intersection / max(1, (X - x) * (Y - y) + (U - u) * (V - v) - intersection)


def repeated(q, records):
    return [
        r
        for r in records
        if r.get("verified")
        and r.get("target")
        and r.get("zone")
        and r.get("source_size")
        and matches(r["expected"].get("reference"), q["destination"])
        and matches(r["expected"].get("object"), q["move_object"])
        and q["contact"] != "keep"
        and not q.get("anchor")
    ]


def associate(c, record):
    """The support must overlap its previous image AND the observed 3-D placement."""
    overlap = [iou(b, record["target"]) for _, _, b in c.entries]
    need(overlap and max(overlap) > 0.52, "same support not visible in current frame")
    target = int(np.argmax(overlap)) + 1
    box, _ = c.get(target)
    x, y, z, r = record["zone"]
    # A real SAM container mask excludes the payload. Include it for occupancy.
    left, top, right, bottom = box
    area = np.s_[top:bottom, left:right]
    cloud = c.o.Pw[area][c.visible[area]]
    on_goal = ((cloud[:, 0] - x) ** 2 + (cloud[:, 1] - y) ** 2 < r**2) & (cloud[:, 2] > z + 0.01)
    need(on_goal.sum() > 20, "previously placed instance not found")
    # Reject the occupied support and everything visually overlapping its contents.
    sizes = np.array(record["source_size"])
    options = []
    for idx, (_, _, b) in enumerate(c.entries, 1):
        if idx == target or iou(box, b) > 0.03:
            continue
        ratio = np.asarray([b[2] - b[0], b[3] - b[1]]) / sizes
        if np.all((ratio > 0.48) & (ratio < 1.9)):
            options.append(idx)
    need(options, "no unplaced instance visible")
    return target, options


def select_other(model, c, rec, q, sheet, step):
    target, options = associate(c, rec)
    step["instance_candidates"] = dict(target=target, available=options)
    response = model.ask(
        'Identify a distinct free object in the gallery. Return JSON {"source":integer}. Return {"source":null} if no matching instance. Choose only from the supplied available IDs.',
        f"Find a free {q['move_object']}. The occupied destination is ID {target}. Available IDs: {options}.",
        [c.o.rgb, sheet],
        native=True,
        limit=64,
    )
    chosen = ref_value(response.get("source"))
    need(type(chosen) == int and chosen in options, "no verified alternate instance")
    box, _ = c.get(chosen)
    item = dict(source=chosen, target=target, constraints={})
    for key, name in q["constraints"].items():
        if set(norm(name)) & set(norm(q["destination"])):
            item["constraints"][key] = target
        elif norm(name) == ["body"] and q.get("grasp_part") and norm(q["grasp_part"]) != ["body"]:
            # Region is measured in the isolated source crop to avoid confusing the two instances.
            crop = Image.fromarray(c.o.rgb).crop(box)
            scale = 384 / max(crop.size)
            crop = crop.resize(tuple(round(scale * v) for v in crop.size), Image.Resampling.BICUBIC)
            answer = model.ask(
                'Ground the requested contact part in this cropped image. Return JSON {"part":[x1,y1,x2,y2]} in 0..1000. Draw a tight box, or null if not visible.',
                str(q["grasp_part"]),
                [crop],
                native=True,
                limit=90,
            )
            part = np.asarray(answer["part"], float)
            need(
                part.shape == (4,) and np.all((part >= 0) & (part <= 1000)) and np.all(part[2:] > part[:2]),
                "unresolved part",
            )
            x, y, X, Y = box
            xy = np.rint(part * [X - x, Y - y, X - x, Y - y] / 1000 + [x, y, x, y]).astype(int)
            need((xy[2] - xy[0]) * (xy[3] - xy[1]) < 0.62 * (X - x) * (Y - y), "part covers body")
            item["part_px"] = xy.tolist()
            item["constraints"][key] = chosen
        else:
            other = model.ask(
                'Locate the named object. Return JSON {"id":integer} with its gallery ID or null if unknown.',
                name,
                [c.o.rgb, sheet],
                native=True,
                limit=48,
            )
            item["constraints"][key] = ref_value(other.get("id"))
    return item

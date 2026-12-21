"""Offline v22g geometry checks using the real V3 pixel/point compiler."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "upper" / "conspace")]
from semcon.v3.brain import Scene
from upper.semcon_v22g.proposals import Candidates, placement, resolve_constraints
from upper.semcon_v22g.spatial import GeometryNA, free_pixel, pixels


class GeometryTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((180, 260))
        self.obs = SimpleNamespace(
            rgb=np.zeros((*x.shape, 3), dtype=np.uint8), valid=np.ones_like(x, bool),
            self_mask=np.zeros_like(x, bool), table_z=0.43,
            Pw=np.stack([0.002 * (x - 130), 0.002 * (y - 90), np.zeros_like(x)], axis=-1),
            dirs=dict(zip(("right", "forward", "up"), np.eye(3))),
        )
        self.sc = Scene(self.obs, [], None)

    def rect(self, x, y, w, h):
        m = np.zeros_like(self.obs.valid)
        m[y:y + h, x:x + w] = True
        return m

    def test_original_mask_numbers_survive_selection_and_sorting(self):
        self.sc.masks = [self.rect(230 - 12 * i, 10, 10, 10 + i) for i in range(18)]
        self.obs.self_mask |= self.sc.masks[-1]
        self.obs.valid[10, 38] = False
        c = Candidates(self.obs, self.sc.masks)
        self.assertEqual(c.gallery().size, (800, 816))
        self.assertEqual([e[1] for e in c.entries], list(range(17, 1, -1)))
        for ref in ("ID #1", [1], 1.0):
            self.assertEqual(c.number(ref), 17)
            np.testing.assert_array_equal(c.get(ref)[1], self.sc.masks[16] & self.obs.valid)
        for ref in (0, 17, True, "2ID5", 1.5):
            with self.assertRaises(ValueError):
                c.get(ref)
        self.assertIsNone(c.number([0, 0, 1000, 1000]))

    def test_coordinates_and_observed_free_space(self):
        self.assertEqual(pixels(self.obs, [1000, 1000]), [259, 179])
        self.assertEqual(pixels(self.obs, [0, 0, 1000, 1000], 4), [0, 0, 260, 180])
        for point in ([np.nan, 2], [-1, 1], [1001, 0]):
            with self.assertRaises(ValueError):
                pixels(self.obs, point)
        self.obs.self_mask[:, :80] = True
        u, v = free_pixel(self.obs, [0, 0, 260, 180], 0.025, [[190, 0, 260, 180]])
        self.assertTrue(80 < u < 190 and self.obs.valid[v, u])
        self.obs.valid[:, 80:190] = False
        with self.assertRaises(ValueError):
            free_pixel(self.obs, [0, 0, 260, 180], 0.025, [[190, 0, 260, 180]])

    def test_constraints_use_actual_masks_and_reject_missing_obstacles(self):
        left, right = self.rect(20, 20, 30, 30), self.rect(50, 20, 30, 30)
        left[25:44, 25:44] = False
        self.sc.masks = [right, left]
        c = Candidates(self.obs, self.sc.masks)
        q = dict(constraints=dict(s0="table", l0="fragile object"))
        for value in (None, 2, 3):
            g = dict(source=2, constraints=dict(l0=value))
            with self.assertRaises(ValueError):
                resolve_constraints(self.sc, c, q, g, c.get(2)[0], None, None, [])
        g = dict(source=2, constraints=dict(l0=1))
        sides = resolve_constraints(self.sc, c, q, g, c.get(2)[0], None, None, [])
        ref = sides["leave_behind"][0]
        self.assertEqual(ref["numbers"], [2])
        np.testing.assert_array_equal(self.sc.mask(ref, "obstacle"), left)
        # A full-frame box must also go through SAM and retain its holes.
        self.sc.sam = SimpleNamespace(mask=lambda rgb, box: (left, None))
        g["constraints"]["l0"] = [0, 0, 1000, 1000]
        sides = resolve_constraints(self.sc, c, q, g, c.get(2)[0], None, None, [])
        np.testing.assert_array_equal(self.sc.mask(sides["leave_behind"][0], "obstacle"), left)
        self.assertEqual(len(c.entries), 2)

    def support(self, *, rim=True, occupied=True):
        surface = self.rect(65, 45, 130, 90)
        self.obs.Pw[surface, 2] = 0.012
        if rim:
            self.obs.Pw[surface & ~self.rect(73, 53, 114, 74), 2] = 0.09
        self.sc.masks = [surface]
        if occupied:
            child = self.rect(115, 75, 30, 30)
            self.obs.Pw[child, 2] = 0.067
            surface[child] = False
            self.sc.masks.insert(0, child)

    def place(self, kind="place_inside", radius=0.022):
        c = Candidates(self.obs, self.sc.masks)
        box, mask = c.get(1)
        detail = {}
        uv, shift = placement(self.sc, c, dict(motion_kind=kind), dict(trajectory={}),
                              box, mask, radius, [], detail)
        self.assertTrue(self.obs.valid[uv[1], uv[0]])
        return self.sc.at(uv, "anchor") + self.sc.shift(shift, "offset"), detail

    def test_carved_out_child_blocks_support_and_inside_slots(self):
        for rim, kind in ((False, "place_on"), (True, "place_inside")):
            self.support(rim=rim)
            goal, detail = self.place(kind)
            child = self.obs.Pw[self.sc.masks[0], :2]
            self.assertGreaterEqual(np.linalg.norm(child - goal[:2], axis=1).min(), 0.022 - 1e-9)
            self.assertAlmostEqual(goal[2], 0.096 if rim else 0.012)
            self.assertAlmostEqual(detail["zone"][2], 0.012)
        with self.assertRaisesRegex(ValueError, "no visible free slot"):
            self.place(radius=0.070)

    def test_rim_and_body_masks_are_separate_from_gallery(self):
        self.support()
        c = Candidates(self.obs, self.sc.masks)
        src, source = c.get(2)
        tgt, container = c.get(1)
        q = dict(destination="basket", constraints=dict(s0="basket rim", s1="body"))
        g = dict(source=2, target=1, constraints=dict(s0=1, s1=2), part_px=[125, 85, 135, 95])
        refs = resolve_constraints(self.sc, c, q, g, src, tgt, container, [])["stay_off"]
        rim, body = [self.sc.mask(r, "constraint") for r in refs]
        self.assertTrue(np.all(self.obs.Pw[rim, 2] == 0.09))
        self.assertFalse(np.any(body[85:95, 125:135]))
        self.assertEqual(body.sum(), source.sum() - 100)
        np.testing.assert_array_equal(c.get(2)[1], source)
        self.assertEqual(len(c.entries), 2)

    def test_left_and_right_placements_stay_beside_reference(self):
        ref = self.rect(120, 80, 20, 20)
        self.obs.Pw[ref, 2] = 0.03
        c = Candidates(self.obs, [ref])
        for relation, side in (("left_of", -1), ("right_of", 1)):
            q = dict(anchor="reference", relation=relation, motion_kind="place_on")
            detail = {}
            placement(self.sc, c, q, dict(trajectory={}), *c.get(1), 0.02, [], detail)
            self.assertGreater(side * detail["zone"][0], 0.04)
            self.assertEqual(detail["zone"][2], 0.0)

    def test_missing_floor_and_closed_lid_cannot_be_treated_as_open(self):
        self.support(occupied=False)
        self.obs.valid[87:94, 127:134] = False
        goal, _ = self.place()
        np.testing.assert_allclose(goal[:2], [-0.001, -0.001], atol=0.002)
        self.obs.valid[53:127, 73:187] = False
        with self.assertRaises(GeometryNA):
            self.place()
        self.obs.valid[:] = True
        self.obs.Pw[self.sc.masks[0], 2] = 0.09
        with self.assertRaises(GeometryNA):
            self.place()


if __name__ == "__main__":
    unittest.main()

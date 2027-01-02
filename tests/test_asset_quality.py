"""Checks for visible openings, continuity and separate downstream decisions."""
import unittest
import numpy as np

from real2sim_ego.utils.asset_quality import (mask_voids, opening_metrics,
                                             select_geometry, assess_asset)
from real2sim_ego.utils.surface_repair import surfaces
from real2sim_ego.scene_assets import _topology
from test_surface_repair import CAMERA, K, MASK, X, Y, select


def measured(hole, reference):
    mask = MASK & ~hole
    y,x = np.where(mask)
    xyz = np.column_stack([(x-40)/500,(y-40)/500,np.zeros(len(x))])
    _,front,_,_ = next(surfaces(xyz,np.zeros_like(xyz,dtype=np.uint8),
                                np.zeros(len(x),int),.002,CAMERA,K,mask,True))
    voids,_ = mask_voids(reference)
    return opening_metrics(front,CAMERA,K,voids,reference.sum())


def candidate(method, coverage, score):
    record = dict(method=method,main_area_fraction=coverage,cloud_coverage=coverage,
                  main_fit=dict(mask_coverage=coverage))
    return score,None,record,"surface_proxy"


class TestQuality(unittest.TestCase):
    def test_large_openings_do_not_saturate_at_review_threshold(self):
        class Patch:
            euler_number = -3
            face_adjacency = []
        def penalty(area):
            return _topology(Patch(),0,dict(measurable=True,extra=4,
                             largest_fraction=.01,total_fraction=area))["penalty"]
        self.assertLess(penalty(.03),penalty(.06))

    def test_unstable_alternatives_balance_multiple_losses(self):
        base = candidate("baseline",.9,.99)
        small = candidate("first",.6,.35)
        broad = candidate("second",.58,.4)
        broad[2].update(cloud_coverage=.74,main_fit=dict(mask_coverage=.78))
        best = select_geometry([], [small,broad], [a[2] for a in (base,small,broad)])
        self.assertEqual(best[2]["method"],"second")
        self.assertGreater(best[2]["continuity_loss"],.08)

    def test_hole_position_and_size(self):
        center = (X-40)**2+(Y-40)**2<7**2
        elsewhere = (X-18)**2+(Y-18)**2<7**2
        supported = measured(center,MASK & ~center)
        shifted = measured(center,MASK & ~elsewhere)
        small = measured((X==40)&(Y==40),MASK)
        self.assertEqual((supported["matched"],supported["extra"]),(1,0))
        self.assertEqual((shifted["matched"],shifted["extra"]),(0,1))
        self.assertGreater(shifted["largest_fraction"],small["largest_fraction"]*20)
        self.assertAlmostEqual(shifted["total_mm2"],4*shifted["total_px2"],places=3)
        self.assertGreater(shifted["largest_equivalent_diameter_mm"],25.)

    def test_border_gap_is_not_an_opening(self):
        cut = MASK & ~((X>35)&(X<40)&(Y<30))
        self.assertEqual(mask_voids(cut)[1],0)
        self.assertEqual(measured(~cut,cut)["extra"],0)

    def test_connected_alternative_beats_fragmented_high_score(self):
        base = candidate("baseline",.91,.52)
        split = candidate("adaptive",.55,.92)
        better = candidate("regularized",.89,.61)
        chosen = select_geometry([], [base,split,better], [c[2] for c in (base,split,better)])
        self.assertEqual(chosen[2]["method"],"regularized")
        self.assertGreater(split[2]["continuity_loss"],.3)

    def test_unsafe_control_never_reinstated(self):
        base = candidate("baseline",.91,.95)
        base[2]["unsafe_faces"] = 5
        split = candidate("adaptive",.55,.66)
        safe = candidate("conservative",.71,.63)
        chosen = select_geometry([], [split,safe], [c[2] for c in (base,split,safe)])
        self.assertEqual(chosen[2]["method"],"conservative")
        self.assertGreater(chosen[2]["continuity_loss"],.08)

    def test_separate_collision_checks(self):
        depth = np.ones_like(X,float)
        mesh,info = select(MASK,depth)
        self.assertEqual(info["visual_quality"],"usable")
        self.assertEqual(info["collision_quality"],"candidate")
        self.assertFalse(info["simulation_ready"])
        chosen = next(a for a in info["attempts"] if a["method"]==info["selected"])
        info["mask_holes"] = 1
        assess_asset(info,chosen,mesh)
        self.assertIn("unrepresented_mask_voids",info["collision_flags"])
        info["mask_holes"] = 0
        holes = chosen["topology"]["openings"]
        holes.update(extra=1,total_fraction=.0001,largest_fraction=.0001)
        assess_asset(info,chosen,mesh)
        self.assertEqual(info["visual_quality"],"usable")
        self.assertEqual(info["collision_quality"],"blocked")
        holes.update(total_fraction=.008,largest_fraction=.008)
        assess_asset(info,chosen,mesh)
        self.assertIn("large_unmatched_openings",info["visual_flags"])
        self.assertEqual(info["visual_quality"],"review")
        _,info = select(MASK,depth,grade="proxy_only")
        self.assertEqual(info["collision_quality"],"blocked")
        self.assertFalse(info["simulation_ready"])


if __name__=="__main__":
    unittest.main()

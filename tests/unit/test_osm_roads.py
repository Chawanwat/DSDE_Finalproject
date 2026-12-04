from shapely.geometry import LineString

from bkk_cctv.scrape.osm_roads import _round_corners


def test_round_corners_keeps_ends_and_stays_near_road():
    bend = LineString([(0, 0), (200, 0), (200, 200)])  # a sharp 90° corner
    soft = _round_corners(bend, radius=25)
    assert soft.coords[0] == (0, 0) and soft.coords[-1] == (200, 200)
    assert len(soft.coords) > len(bend.coords)          # the corner became an arc
    assert soft.hausdorff_distance(bend) < 25           # never far from the real road
    assert all(abs(soft.project(soft.interpolate(d)) - d) < 1e-6  # no back-tracking
               for d in range(0, int(soft.length), 10))


def test_round_corners_leaves_straight_and_short_lines():
    straight = LineString([(0, 0), (50, 0), (100, 0)])
    assert _round_corners(straight).equals(straight)
    two = LineString([(0, 0), (10, 10)])
    assert list(_round_corners(two).coords) == list(two.coords)

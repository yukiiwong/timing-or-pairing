import math
import tempfile
from pathlib import Path

import numpy as np

from timing_or_pairing import events, lanelet, synthetic
from timing_or_pairing.events import DT, SIM, T, Passage
from timing_or_pairing.junction import Junction


def test_utm_reference_values():
    # On the central meridian the northing is 0.9996 times the meridian arc of WGS84 (4 984 944.378 m at 45 degrees).
    x, y = lanelet.latlon_to_utm(45.0, 9.0)
    assert abs(x - 500000.0) < 1e-6 and abs(y - 0.9996 * 4984944.378) < 0.01
    x, y = lanelet.latlon_to_utm(0.0, 9.0)
    assert abs(x - 500000.0) < 1e-6 and abs(y) < 1e-6


def test_lane_is_the_same_for_every_digitising_order():
    left, right = np.array([[0, 1], [5, 1], [10, 1.0]]), np.array([[0, -1], [10, -1.0]])
    lanes = [lanelet.make_lane(1, "road", a, b) for a in (left, left[::-1]) for b in (right, right[::-1])]
    for lane in lanes:
        assert np.allclose(lane.centre[0], [0, 0]) and np.allclose(lane.centre[-1], [10, 0])
        assert abs(lane.polygon.area - 20.0) < 1e-9 and abs(lane.heading_at([5, 0])) < 1e-12


def _latlon(x, y):
    """Inverse of latlon_to_utm by Newton steps."""
    q = np.array([50.8, 6.1])
    for _ in range(20):
        f = np.array(lanelet.latlon_to_utm(*q)) - [x, y]
        h = 1e-6
        J = np.stack([(np.array(lanelet.latlon_to_utm(*(q + h * e))) - np.array(lanelet.latlon_to_utm(*(q - h * e)))) / (2 * h)
                      for e in np.eye(2)], 1)
        q = q - np.linalg.solve(J, f)
    return q


def write_map(path, origin):
    """The synthetic junction as a Lanelet2 OSM file; every third boundary runs against the driving direction."""
    xml, node, way, relations = ["<osm>"], 0, 0, []
    for i, sides in synthetic.boundaries().items():
        members = []
        for role, line in zip(("left", "right"), sides):
            refs = []
            for p in line[::3].tolist() + [line[-1].tolist()]:
                node += 1
                lat, lon = _latlon(p[0] + origin[0], p[1] + origin[1])
                xml.append(f'<node id="{node}" lat="{lat:.12f}" lon="{lon:.12f}"/>')
                refs.append(node)
            way += 1
            refs = refs[::-1] if way % 3 == 0 else refs
            relations.append(f'<way id="{way}">' + "".join(f'<nd ref="{r}"/>' for r in refs) + "</way>")
            members.append(f'<member type="way" ref="{way}" role="{role}"/>')
        relations.append(f'<relation id="{i}">{"".join(members)}<tag k="type" v="lanelet"/><tag k="subtype" v="road"/></relation>')
    path.write_text("".join(xml + relations) + "</osm>")


def test_osm_map_gives_the_junction_it_was_written_from():
    origin, path = (295000.0, 5628000.0), Path(tempfile.mkdtemp()) / "map.osm"
    write_map(path, origin)
    J, K = Junction(lanelet.read_lanes(path, origin)), synthetic.junction()
    assert [z.lanes for z in J.zones] == [z.lanes for z in K.zones]
    assert max(abs(a.area - b.area) for a, b in zip(J.zones, K.zones)) < 0.2


def test_four_leg_junction():
    J = synthetic.junction()
    s = J.summary()
    assert (s["legs"], s["movement_lanes"], s["merge_zones"]) == (4, 12, 12)
    zones = {frozenset(z.lanes) for z in J.zones if not z.merge}

    def lane(leg, turn):                                # turn: exit leg minus entry leg; 1 right, 2 straight, 3 left
        return 100 + 10 * leg + (leg + turn) % 4

    # the 16 crossing points of a four-leg junction, each written once
    points = set()
    for g in range(4):
        points |= {frozenset((lane(g, 2), lane((g + 1) % 4, 2))), frozenset((lane(g, 2), lane((g + 2) % 4, 3))),
                   frozenset((lane(g, 3), lane((g + 1) % 4, 3)))}
        points |= {frozenset((lane(g, 2), lane((g + k) % 4, 3))) for k in (1, 3)
                   if (g + 2) % 4 != (g + k + 3) % 4}   # a left turn into the same exit is a merge
    assert len(points) == 16 and points <= zones
    # rotating the junction by a quarter turn maps the zones onto themselves

    def rotated(m):
        g, h = divmod(m - 100, 10)
        return lane((g + 1) % 4, (h - g) % 4)

    assert {frozenset(map(rotated, z)) for z in zones} == zones


def _changed_junction(extra=(), without_leg=None):
    """The synthetic junction with more lanes (id, centre line) or with one leg taken away."""
    lanes = {i: lanelet.make_lane(i, "road", *sides) for i, sides in synthetic.boundaries().items()
             if without_leg is None or (i // 10 != without_leg and not (i >= 100 and without_leg in divmod(i - 100, 10)))}
    for i, line in extra:
        s = np.linspace(0.0, 1.0, 20)[:, None]
        lanes[i] = lanelet.make_lane(i, "road", *synthetic._band((1 - s) * np.array(line[0], float) + s * np.array(line[1], float)))
    return Junction(lanes)


def test_side_road_and_driveway_leave_the_junction_unchanged():
    J = synthetic.junction()
    x, y = J.lanes[0].centre[0]                                             # start of the entry lane from the east
    main, side = (900, ((x + 40, y), (x, y))), (901, ((x, y + 25), (x, y)))
    across = (902, ((-10.0, 45.0), (10.0, 45.0)))                           # crosses the northern exit and entry lanes
    for extra in ((main,), (main, side), (main, side, across)):
        K = _changed_junction(extra)
        assert [z.lanes for z in K.zones if 902 not in z.lanes] == [z.lanes for z in J.zones], extra
        assert len({K.leg[m] for m in J.movement}) == 4 and all(K.leg[i] == K.leg[101] for i, _ in extra if i < 902)
        assert K.reach[0] == {101, 102, 103} and K.reach[900] == {101, 102, 103}


def test_t_junction():
    for leg in range(4):
        J = _changed_junction(without_leg=leg)
        s = J.summary()
        assert (s["legs"], s["movement_lanes"], s["merge_zones"]) == (3, 6, 3) and s["crossing_zones"] >= 3


def test_a_very_short_lane_is_not_jumped_over():
    lanes = dict(synthetic.junction().lanes)
    x, y = lanes.pop(0).centre[-1]                                          # end of the entry lane from the east
    far = (0.0, 0.3, 4.0, 8.0, 12.0, 16.0, 60.0)                            # the same entry in six lanes, the last one 0.3 m long
    for k, (a, b) in enumerate(zip(far, far[1:])):
        lanes[900 + k] = lanelet.make_lane(900 + k, "road", *synthetic._band(np.linspace((x + b, y), (x + a, y), 20)))
    J = Junction(lanes)
    assert set(J.succ[901]) == {900, 101, 102, 103}                         # lane 901 ends within JOIN of the junction as well
    assert len(J.zones) == len(synthetic.junction().zones)
    assert {i: set(r) for i, r in J.reach.items() if i >= 900} == {i: {101, 102, 103} for i in (900, 901, 902, 903)}


def test_vehicle_state_on_the_map():
    J = synthetic.junction()
    path = np.concatenate([J.lanes[0].centre, J.lanes[101].centre[1:]])     # from the east leg, right turn to the north

    def state(end, step=1):
        pos = path[end - 14 * step:end + 1:step]
        d = np.diff(path, axis=0)[end - 1]
        return J.vehicle_state(pos, np.full(15, math.atan2(d[1], d[0])), np.ones(15, bool))

    leg, n = J.leg[0], lanelet.N_CENTRE
    assert state(n // 2) == (leg, {101, 102, 103})                          # on the entry lane every turn is possible
    assert state(n - 1 + n // 2) == (leg, {101})                            # on the turning lane the turn is known
    exit_lane = J.lanes[1].centre
    assert J.vehicle_state(exit_lane[10:25], np.zeros(15), np.ones(15, bool)) is None
    assert J.vehicle_state(J.lanes[0].centre[30:15:-1], np.zeros(15), np.ones(15, bool)) is None    # against traffic


def _gap_by_definition(a, b):
    if not a.any() or not b.any():
        return None
    if (a & b).any():
        return SIM
    first, second = (a, b) if np.argmax(a) < np.argmax(b) else (b, a)
    enter = int(np.argmax(second))
    return DT * (enter - int(np.flatnonzero(first[:enter])[-1]) - 1)


def test_gap_grid_follows_the_definition():
    rng = np.random.default_rng(1)
    for share in (0.03, 0.1, 0.3, 0.7):
        a, b = rng.random((40, T)) < share, rng.random((50, T)) < share
        g = events.gaps(Passage(a), Passage(b))
        for i in range(40):
            for j in range(50):
                want = _gap_by_definition(a[i], b[j])
                assert np.isnan(g[i, j]) if want is None else (g[i, j] == want or abs(g[i, j] - want) < 1e-12)


def test_known_gaps_bins_and_truncated_records():
    def o(*k):
        return np.isin(np.arange(T), k)[None]

    def gap(a, b):
        return events.gaps(Passage(a), Passage(b))[0, 0]

    assert abs(gap(o(3, 4, 5), o(8, 9)) - 0.4) < 1e-12 and abs(gap(o(8, 9), o(3, 4, 5)) - 0.4) < 1e-12
    assert gap(o(3, 4, 5), o(6)) == 0.0 and gap(o(3, 4, 5), o(5, 6)) == SIM and np.isnan(gap(o(3), o()))
    assert abs(gap(o(1, 2, 7), o(10)) - 0.4) < 1e-12                        # the zone may be entered twice
    assert [events.gap_bin(x) for x in (SIM, 0.0, 0.8, 1.0, 2.0, 3.0, 4.6)] == [0, 1, 1, 2, 3, 4, 4]
    assert events.flags(np.array([SIM, np.nan, 0.4, 1.4, 3.0])).tolist() == [[1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 1, 1],
                                                                              [0, 1, 1, 0], [0, 1, 0, 0]]

    def event(n):
        seen = np.arange(T) < n
        a, b = np.stack([o(3, 4), o(10)]) & seen, np.stack([o(9), o(11)]) & seen
        return events.recorded_event(Passage(a), Passage(b), n)

    assert event(T) == (True, 0.0)                                          # the smaller gap of two zones counts
    ok, g = event(10)
    assert ok and abs(g - 0.8) < 1e-12                                      # already co-entered when the record ends
    ok, g = event(8)
    assert not ok and np.isnan(g)                                           # unknown

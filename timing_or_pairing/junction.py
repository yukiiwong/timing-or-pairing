"""Legs, movement lanes and conflict zones of an intersection, derived from the map alone.

A leg is a group of entry lanes that start side by side or join before the junction.  A lane that can be reached from
exactly one leg belongs to that leg; a lane reached from several legs lies behind the junction (an exit).  Two lanes of
different legs whose polygons overlap by more than MIN_AREA form a conflict zone, and the lanes that take part in a zone
are the movement lanes.  No trajectory is used here.  Look at the picture from `svg` before you use a new map.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import shapely

MIN_AREA = 1.0          # m^2, smallest overlap that counts as a conflict zone
JOIN = 1.0              # m, largest distance between the end of a lane and the start of its successor
MAX_STEPS = 4           # lanes between a vehicle and a movement lane that still count as approaching
LANE_BUFFER = 0.5       # m
MAX_HEADING_DIFF = math.radians(45.0)
SIDE_BY_SIDE = 8.0      # m, entry lanes that start this close and in the same direction share a leg


def wrap(a):
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Zone:
    lanes: tuple[int, int]
    polygon: shapely.Geometry
    area: float
    centroid: np.ndarray
    merge: bool             # the two lanes lead into the same exit lane


class Junction:
    def __init__(self, lanes, max_steps: int = MAX_STEPS, min_area: float = MIN_AREA):
        self.lanes = lanes
        self.ids = sorted(lanes)
        self.succ = {i: [j for j in self.ids if j != i
                         and np.linalg.norm(lanes[i].centre[-1] - lanes[j].centre[0]) <= JOIN] for i in self.ids}
        overlap = self._overlaps(min_area)
        self.leg = self._legs(overlap)
        self.zones, self.zone_of = [], {}
        for (a, b), g in overlap.items():
            if a in self.leg and b in self.leg and self.leg[a] != self.leg[b]:
                self.zone_of[(a, b)] = self.zone_of[(b, a)] = len(self.zones)
                shapely.prepare(g)
                self.zones.append(Zone((a, b), g, float(g.area), np.array(g.centroid.coords[0]), self._merge(a, b)))
        self.movement = {m for z in self.zones for m in z.lanes}
        self.reach = {i: r for i in self.ids if i in self.leg and (r := self._reach(i, max_steps))}
        self._buffered = np.array([lanes[i].polygon.buffer(LANE_BUFFER) for i in self.ids], dtype=object)
        shapely.prepare(self._buffered)

    # ------------------------------------------------------------------ map structure
    def _merge(self, a: int, b: int) -> bool:
        return bool(set(self.succ[a]) & set(self.succ[b]))

    def _overlaps(self, min_area: float) -> dict[tuple[int, int], shapely.Geometry]:
        polygons = np.array([self.lanes[i].polygon for i in self.ids], dtype=object)
        x, y = shapely.STRtree(polygons).query(polygons, predicate="intersects")
        pairs = sorted((a, b) for a, b in zip(x.tolist(), y.tolist()) if a < b)
        common = [(self.ids[a], self.ids[b], polygons[a].intersection(polygons[b])) for a, b in pairs]
        return {(a, b): g for a, b, g in common if g.area > min_area}

    def _legs(self, overlap) -> dict[int, int]:
        lanes, pred = self.lanes, defaultdict(list)
        for i, js in self.succ.items():
            for j in js:
                pred[j].append(i)
        roots = [i for i in self.ids if not pred[i]]
        ahead = {}                                      # every lane that can be reached from a lane, itself included
        for i in self.ids:
            seen, stack = {i}, [i]
            while stack:
                for j in self.succ[stack.pop()]:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
            ahead[i] = seen
        origin = defaultdict(set)
        for r in roots:
            for i in ahead[r]:
                origin[i].add(r)
        parent = {r: r for r in roots}

        def find(r):
            while parent[r] != r:
                r = parent[r]
            return r

        for a in roots:
            la = lanes[a]
            for b in self.ids:
                if a == b:
                    continue
                lb = lanes[b]
                neighbour = la.left_way != -1 and (la.left_way == lb.right_way or la.right_way == lb.left_way)
                beside = (b in parent and np.linalg.norm(la.centre[0] - lb.centre[0]) <= SIDE_BY_SIDE
                          and abs(wrap(la.start_heading - lb.start_heading)) <= MAX_HEADING_DIFF)
                if (neighbour and len(origin[b]) == 1) or beside:
                    parent[find(a)] = find(next(iter(origin[b])))
        # Two entries that join ahead of a crossing, and do not cross each other, are one leg: a side road or a bus bay
        # that leads into an approach.  Behind the junction the entries that share a lane have crossed before.
        while True:
            legs = {i: frozenset(find(r) for r in rs) for i, rs in origin.items()}
            crossing = [(a, b) for a, b in overlap if a in legs and b in legs and not legs[a] & legs[b]
                        and not self._merge(a, b)]
            crossed = {i for pair in crossing for i in pair}
            rivals = {legs[a] | legs[b] for a, b in crossing if len(legs[a]) == len(legs[b]) == 1}
            joined = next((legs[i] for i in self.ids if i in legs and len(legs[i]) == 2 and legs[i] not in rivals
                           and ahead[i] & crossed), None)
            if joined is None:
                break
            a, b = sorted(joined)
            parent[b] = a
        number = {r: k for k, r in enumerate(sorted({find(r) for r in roots}))}
        return {i: number[next(iter(o))] for i, o in legs.items() if len(o) == 1}

    def _next(self, k: int) -> list[int]:
        """Successors of lane k, without the links into a movement lane that jump over a lane shorter than JOIN."""
        between = {m for j in self.succ[k] if j not in self.movement for m in self.succ[j]}
        return [j for j in self.succ[k] if j not in self.movement or j not in between]

    def _reach(self, i: int, max_steps: int) -> frozenset[int]:
        """Movement lanes that a vehicle on lane i can still drive over, lane i included."""
        found, front, seen = {i} & self.movement, {i}, {i}
        for _ in range(max_steps):
            front = {j for k in front for j in self._next(k) if j in self.leg} - seen
            seen |= front
            found |= front & self.movement
        return frozenset(found)

    def summary(self) -> dict:
        return dict(road_lanes=len(self.lanes), legs=len({self.leg[m] for m in self.movement}),
                    movement_lanes=len(self.movement), zones=len(self.zones),
                    crossing_zones=sum(not z.merge for z in self.zones), merge_zones=sum(z.merge for z in self.zones),
                    zone_area_m2=[round(min(z.area for z in self.zones), 2), round(max(z.area for z in self.zones), 2)]
                    if self.zones else None,
                    zone_list=[[*z.lanes, round(z.area, 2), z.merge] for z in self.zones])

    def svg(self, scale: float = 6.0, margin: float = 25.0, labels: bool = True) -> str:
        """Picture of the lanes (grey), movement lanes (one colour per leg) and conflict zones, to check a map by eye."""
        b = np.array([self.lanes[i].polygon.bounds for i in self.movement or self.ids])
        x0, y0, x1, y1 = b[:, 0].min() - margin, b[:, 1].min() - margin, b[:, 2].max() + margin, b[:, 3].max() + margin
        colours = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9")

        def shape(g, style):
            parts = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon"]
            return "".join('<polygon points="' + " ".join(f"{(x - x0) * scale:.1f},{(y1 - y) * scale:.1f}"
                           for x, y in q.exterior.coords) + f'" {style}/>' for q in parts)

        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {(x1 - x0) * scale:.0f} {(y1 - y0) * scale:.0f}" '
               'font-family="sans-serif" font-size="11"><rect width="100%" height="100%" fill="#fff"/>']
        out += [shape(self.lanes[i].polygon, 'fill="#e8e8e8" stroke="#999" stroke-width="0.6"') for i in self.ids]
        out += [shape(self.lanes[i].polygon, f'fill="{colours[self.leg[i] % len(colours)]}" fill-opacity="0.18" '
                      f'stroke="{colours[self.leg[i] % len(colours)]}"') for i in sorted(self.movement)]
        for k, z in enumerate(self.zones):
            out.append(shape(z.polygon, f'fill="{"#777" if z.merge else "#c00"}" fill-opacity="0.22" stroke="none"'))
        for i in self.ids if labels else ():
            x, y = self.lanes[i].centre[len(self.lanes[i].centre) // 2]
            if x0 < x < x1 and y0 < y < y1:
                out.append(f'<text x="{(x - x0) * scale:.1f}" y="{(y1 - y) * scale:.1f}" text-anchor="middle">{i}</text>')
        return "\n".join(out) + "\n</svg>\n"

    # ------------------------------------------------------------------ vehicles on the map
    def lanes_at(self, p, heading: float) -> list[int]:
        hit = np.flatnonzero(shapely.contains_xy(self._buffered, float(p[0]), float(p[1])))
        return [self.ids[k] for k in hit
                if abs(wrap(heading - self.lanes[self.ids[k]].heading_at(p))) <= MAX_HEADING_DIFF]

    def vehicle_state(self, pos, heading, valid):
        """Leg and possible movement lanes of a vehicle from its history (last sample = forecast origin).

        Returns (leg, frozenset of movement lanes), or None when the vehicle is not approaching the junction or its
        leg is ambiguous.  If the lanes at the origin belong to several legs, the most recent earlier sample that
        singles out one of them decides.
        """
        def by_leg(k):
            out = defaultdict(set)
            for i in self.lanes_at(pos[k], heading[k]):
                if i in self.reach:
                    out[self.leg[i]] |= self.reach[i]
            return out

        now = by_leg(-1) if valid[-1] else {}
        legs = set(now)
        if len(legs) > 1:
            for k in range(len(pos) - 2, -1, -1):
                if valid[k]:
                    earlier = set(by_leg(k)) & legs
                    if len(earlier) == 1:
                        legs = earlier
                        break
        if len(legs) != 1:
            return None
        leg = next(iter(legs))
        return leg, frozenset(now[leg])

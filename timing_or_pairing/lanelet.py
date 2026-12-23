"""Lanelet2 maps of the inD intersections in the metric frame of the recordings."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import shapely

ROAD_SUBTYPES = ("road", "bus_lane")
N_CENTRE = 32


def latlon_to_utm(lat: float, lon: float, zone: int = 32) -> tuple[float, float]:
    """WGS84 latitude and longitude in degrees -> UTM easting and northing in metres.

    Northern hemisphere, series of Snyder (1987, USGS Professional Paper 1395).  Aachen lies in zone 32.
    """
    a, e2, k0 = 6378137.0, 0.00669438, 0.9996
    ep2 = e2 / (1.0 - e2)
    phi = math.radians(lat)
    lam = math.radians(lon) - math.radians(6 * zone - 183)
    s, c, t = math.sin(phi), math.cos(phi), math.tan(phi)
    n = a / math.sqrt(1.0 - e2 * s * s)
    T, C, A = t * t, ep2 * c * c, lam * c
    m = a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * phi)
             + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * phi)
             - (35 * e2**3 / 3072) * math.sin(6 * phi))
    x = k0 * n * (A + (1 - T + C) * A**3 / 6 + (5 - 18 * T + T * T + 72 * C - 58 * ep2) * A**5 / 120) + 500000.0
    y = k0 * (m + n * t * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A**4 / 24
                           + (61 - 58 * T + T * T + 600 * C - 330 * ep2) * A**6 / 720))
    return x, y


@dataclass(frozen=True)
class Lane:
    """One lanelet, with its boundaries ordered along the driving direction."""
    id: int
    subtype: str
    left_way: int
    right_way: int
    centre: np.ndarray          # (N_CENTRE, 2)
    polygon: shapely.Polygon

    @property
    def start_heading(self) -> float:
        d = self.centre[1] - self.centre[0]
        return math.atan2(d[1], d[0])

    def heading_at(self, p) -> float:
        """Direction of the centre-line segment whose midpoint is nearest to p."""
        middle = 0.5 * (self.centre[1:] + self.centre[:-1])
        k = int(np.argmin(np.linalg.norm(middle - np.asarray(p), axis=1)))
        d = self.centre[k + 1] - self.centre[k]
        return math.atan2(d[1], d[0])


def _resample(p: np.ndarray, n: int) -> np.ndarray:
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)


def make_lane(lane_id: int, subtype: str, left, right, left_way: int = -1, right_way: int = -1) -> Lane:
    """Build a lane from its two boundaries, whatever order they were digitised in.

    The right boundary is first turned to run parallel to the left one.  The driving direction is the one that
    leaves the left boundary on the left, which makes the ring left + reversed(right) clockwise.
    """
    L, R = np.asarray(left, float), np.asarray(right, float)
    same = np.linalg.norm(L[0] - R[0]) + np.linalg.norm(L[-1] - R[-1])
    swapped = np.linalg.norm(L[0] - R[-1]) + np.linalg.norm(L[-1] - R[0])
    if swapped < same:
        R = R[::-1]
    ring = np.concatenate([L, R[::-1]])
    x, y = ring.T
    if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0.0:
        L, R = L[::-1], R[::-1]
        ring = np.concatenate([L, R[::-1]])
    polygon = shapely.Polygon(ring)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    centre = 0.5 * (_resample(L, N_CENTRE) + _resample(R, N_CENTRE))
    return Lane(lane_id, subtype, left_way, right_way, centre, polygon)


def read_lanes(osm_path, utm_origin, subtypes=ROAD_SUBTYPES) -> dict[int, Lane]:
    """Lanes of a Lanelet2 OSM file in local coordinates: UTM minus (xUtmOrigin, yUtmOrigin) of the recording."""
    root = ET.parse(osm_path).getroot()
    nodes = {}
    for n in root.findall("node"):
        x, y = latlon_to_utm(float(n.attrib["lat"]), float(n.attrib["lon"]))
        nodes[int(n.attrib["id"])] = (x - utm_origin[0], y - utm_origin[1])
    ways = {int(w.attrib["id"]): [int(nd.attrib["ref"]) for nd in w.findall("nd")] for w in root.findall("way")}
    lanes = {}
    for r in root.findall("relation"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in r.findall("tag")}
        if tags.get("type") != "lanelet" or tags.get("subtype") not in subtypes:
            continue
        side = {m.attrib["role"]: int(m.attrib["ref"]) for m in r.findall("member")
                if m.attrib.get("type") == "way" and m.attrib.get("role") in ("left", "right")}
        if len(side) != 2:
            continue
        lane_id = int(r.attrib["id"])
        lanes[lane_id] = make_lane(lane_id, tags["subtype"], [nodes[i] for i in ways[side["left"]]],
                                   [nodes[i] for i in ways[side["right"]]], side["left"], side["right"])
    return lanes

"""Virtual-line counter: every track ID is counted at most once."""
from __future__ import annotations
from dataclasses import dataclass, field

Point = tuple[float, float]


def _side(a: Point, b: Point, p: Point) -> float:
    """Signed area: >0 if p is left of a->b, <0 right, 0 on the line."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(p1: Point, p2: Point, a: Point, b: Point) -> bool:
    d1, d2 = _side(a, b, p1), _side(a, b, p2)
    d3, d4 = _side(p1, p2, a), _side(p1, p2, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


@dataclass
class LineCounter:
    """Counts a track the first time its path crosses the segment a-b.

    Because a track id is stored in ``counted`` the moment it crosses, an object
    that jitters back and forth over the line, or is lost and re-found by the
    tracker under the *same* id, is never counted twice.
    ``count_in`` = crossed from the right of a->b to the left; ``count_out`` the reverse.
    """
    a: Point
    b: Point
    last: dict[int, Point] = field(default_factory=dict)
    counted: dict[int, str] = field(default_factory=dict)  # id -> "in" | "out"

    @property
    def count_in(self) -> int:
        return sum(v == "in" for v in self.counted.values())

    @property
    def count_out(self) -> int:
        return sum(v == "out" for v in self.counted.values())

    @property
    def total(self) -> int:
        return len(self.counted)

    def update(self, track_id: int, point: Point) -> str | None:
        prev = self.last.get(track_id)
        self.last[track_id] = point
        if prev is None or track_id in self.counted:
            return None
        if _segments_intersect(prev, point, self.a, self.b):
            direction = "in" if _side(self.a, self.b, point) > 0 else "out"
            self.counted[track_id] = direction
            return direction
        return None


def line_from_fraction(width: int, height: int, orientation: str, frac: float):
    """Build a full-width horizontal or full-height vertical counting line."""
    if orientation == "horizontal":
        y = height * frac
        return (0.0, y), (float(width), y)
    x = width * frac
    return (x, 0.0), (x, float(height))

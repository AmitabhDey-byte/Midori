"""Plan collision-free segments around known, axis-aligned walls in the arena."""

from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

from .intents import GOALS


Point = tuple[float, float]
# Keep the planned centre line away from swinging legs. Leave extra room at
# bends because the policy approaches each marker with a foot, not the chassis.
PATH_MARGIN = 0.27
CORNER_MARGIN = 0.38
STOP_MARGIN = 0.20
LIMIT = 1.20
MAX_LEG = 1.15  # Longest goal distance in the navigation curriculum.


def split_route(start: Point, waypoints: list[Point]) -> list[Point]:
    route = []
    for end in waypoints:
        count = max(1, math.ceil(math.dist(start, end) / MAX_LEG))
        for i in range(1, count):
            route.append(tuple(a + (b - a) * i / count for a, b in zip(start, end)))
        route.append(end)
        start = end
    return route


@dataclass(frozen=True)
class Wall:
    x: float
    y: float
    width: float
    depth: float

    def corners(self):
        for x in (self.x - self.width / 2 - CORNER_MARGIN, self.x + self.width / 2 + CORNER_MARGIN):
            for y in (self.y - self.depth / 2 - CORNER_MARGIN, self.y + self.depth / 2 + CORNER_MARGIN):
                if max(abs(x), abs(y)) <= LIMIT:
                    yield x, y

    def distance(self, point: Point) -> float:
        return math.hypot(max(0, abs(point[0] - self.x) - self.width / 2),
                          max(0, abs(point[1] - self.y) - self.depth / 2))

    def blocks(self, start: Point, end: Point, margin: float) -> bool:
        """Intersect the finite segment with the two slabs of an expanded box."""
        enter, leave = 0.0, 1.0
        for a, b, center, extent in zip(start, end, (self.x, self.y), (self.width, self.depth)):
            half = extent / 2 + margin
            if a == b:
                if abs(a - center) > half:
                    return False
                continue
            lo, hi = sorted(((center - half - a) / (b - a), (center + half - a) / (b - a)))
            enter, leave = max(enter, lo), min(leave, hi)
            if enter > leave:
                return False
        return True


def _numbers(values, count):
    if (not isinstance(values, list) or len(values) != count
            or any(type(x) not in (int, float) or not -3 <= x <= 3 for x in values)):
        raise ValueError(f"Expected {count} finite numbers in metres in the arena map")
    return tuple(float(x) for x in values)


@dataclass(frozen=True)
class Arena:
    goals: dict[str, Point]
    walls: tuple[Wall, ...] = ()

    @classmethod
    def load(cls, path: Path):
        spec = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(spec, dict) or set(spec) != {"goals", "walls"}:
            raise ValueError("Map must contain exactly 'goals' and 'walls'")
        if not isinstance(spec["walls"], list) or len(spec["walls"]) > 32:
            raise ValueError("Provide a list of up to 32 walls [center_x, center_y, width, depth]")
        walls = tuple(Wall(*_numbers(row, 4)) for row in spec["walls"])
        for wall in walls:
            if (min(wall.width, wall.depth) <= 0 or abs(wall.x) + wall.width / 2 > 1.5
                    or abs(wall.y) + wall.depth / 2 > 1.5):
                raise ValueError("Walls must have positive dimensions and fit in the 3 m arena")
        if not isinstance(spec["goals"], dict) or not spec["goals"]:
            raise ValueError("Provide at least one checkpoint A, B, C or D")
        goals = {}
        for key, values in spec["goals"].items():
            if key.lower() not in GOALS or key.lower() in goals:
                raise ValueError("Use unique checkpoint names A, B, C or D")
            xy = _numbers(values, 2)
            if max(map(abs, xy)) > LIMIT or math.hypot(*xy) < 0.25:
                raise ValueError(f"Checkpoint {key} must be within ±1.2 m and 0.25 m from the start")
            goals[key.lower()] = xy
        arena = cls(goals, walls)
        for point in [(0.0, 0.0), *goals.values()]:
            if not arena.clear(point, point):
                raise ValueError(f"Start or checkpoint {point} is too close to a wall")
        return arena

    def clear(self, start, end, margin=PATH_MARGIN):
        return not any(wall.blocks(start, end, margin) for wall in self.walls)

    def plan(self, start: Point, goal: Point) -> list[Point]:
        """Shortest path through visible buffered corners, excluding the start."""
        if self.clear(start, goal):
            return split_route(start, [goal])
        nodes = [goal, *(p for wall in self.walls for p in wall.corners() if self.clear(p, p))]
        costs = {start: 0.0}
        queue = [(0.0, start, [])]
        while queue:
            cost, point, route = heapq.heappop(queue)
            if point == goal:
                return split_route(start, route)
            if cost > costs[point]:
                continue
            for other in nodes:
                total = cost + math.dist(point, other)
                if total < costs.get(other, math.inf) and self.clear(point, other):
                    costs[other] = total
                    heapq.heappush(queue, (total, other, [*route, other]))
        raise ValueError("No route with enough clearance to this checkpoint")

    def world(self, model_path: Path):
        """Build the physics obstacles from exactly the geometry used for planning."""
        xml = ET.parse(model_path).getroot()
        world = xml.find("worldbody")
        for index, wall in enumerate(self.walls):
            ET.SubElement(world, "geom", {
                "name": f"wall_{index}", "class": "contact", "type": "box",
                "pos": f"{wall.x} {wall.y} 0.10", "size": f"{wall.width / 2} {wall.depth / 2} 0.10",
                "rgba": "0.18 0.32 0.44 1",
            })
        assets = {m.get("file"): (model_path.parent / m.get("file")).read_bytes()
                  for m in xml.findall(".//mesh[@file]")}
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), assets)
        return model, mujoco.MjData(model)

"""Render the measured path of a headless arena mission without opening a GUI."""

from dataclasses import dataclass, field

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .arena import Arena, Point


@dataclass
class Leg:
    intent: str
    points: list[Point]
    seconds: float = 0.0
    success: bool = False

    @property
    def label(self):
        if self.intent.startswith("go_"):
            return f"Checkpoint {self.intent[-1].upper()}"
        return self.intent.capitalize()


@dataclass
class Trace:
    arena: Arena
    legs: list[Leg] = field(default_factory=list)

    def start(self, intent, position):
        self.legs.append(Leg(intent, [position]))

    def sample(self, position, info, done):
        leg = self.legs[-1]
        leg.points.append(position)
        leg.seconds = info["elapsed_seconds"]
        leg.success = done and bool(info["is_success"])

    def save(self, path):
        ink, muted = "#153035", "#526a72"
        colors = ("#007a72", "#b44b21", "#3b60b3", "#8b418a", "#9b6907", "#137894")
        height = max(5.6, 3.0 + 0.43 * len(self.legs))
        fig = Figure(figsize=(10, height), facecolor="#f8faf9")
        ax = fig.add_axes([0.06, 0.5 - 2.32 / height, 0.48, 4.64 / height])
        ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal", facecolor="white")
        ax.set_axisbelow(True)
        ax.grid(color="#e5ebea", linewidth=0.8)
        ax.tick_params(axis="both", length=0, pad=6, labelsize=9, colors=muted)
        for spine in ax.spines.values():
            spine.set_color("#b9c9c6")
        ax.set_xlabel("Arena X (m)", color=muted, labelpad=6)
        ax.set_ylabel("Arena Y (m)", color=muted)
        for wall in self.arena.walls:
            ax.add_patch(Rectangle((wall.x - wall.width / 2, wall.y - wall.depth / 2),
                                   wall.width, wall.depth, facecolor=ink))
        for key, (x, y) in self.arena.goals.items():
            ax.text(x, y, key.upper(), ha="center", va="center", weight="bold", color="white",
                    bbox=dict(boxstyle="circle,pad=0.33", edgecolor="white", facecolor=ink), zorder=5)
        ax.plot(0, 0, "o", color=ink, markersize=6, zorder=5)
        ax.text(-0.05, 0, "Start", ha="right", va="center", color=ink, size=9)
        fig.text(0.60, 1 - 0.54 / height, "MIDORI   /   MUJOCO", color=colors[0], size=10, weight="bold")
        fig.text(0.60, 1 - 0.99 / height, "Arena patrol", color=ink, size=23, weight="bold")
        fig.text(0.60, 1 - 1.34 / height, "Chassis path at each policy decision", color=muted, size=10)
        for i, leg in enumerate(self.legs):
            color = colors[i % len(colors)]
            ax.plot(*zip(*leg.points), color=color, linewidth=2.25, solid_capstyle="round", alpha=0.92)
            row = 1 - (1.94 + 0.43 * i) / height
            fig.text(0.60, row, f"{i + 1:02}", size=10, weight="bold", color=color)
            fig.text(0.65, row, leg.label, size=11, weight="bold", color=color)
            fig.text(0.95, row, f"{leg.seconds:.1f} s" if leg.success else "Incomplete",
                     size=11, color=ink, ha="right")
        elapsed = sum(leg.seconds for leg in self.legs)
        completed = sum(leg.success for leg in self.legs)
        fig.text(0.60, 0.71 / height, f"{elapsed:.1f} simulated seconds   /   {completed} of {len(self.legs)} complete",
                 color=ink, size=10, weight="bold")
        fig.text(0.60, 0.38 / height, "Letters mark goals. Solid bars mark walls.", size=9, color=muted)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=160)

"""Dependency-free 2D multi-agent engine for a Social ODE inspired prototype.

IMPORTANT: This is a hand-designed steering / repulsion baseline, NOT the
learned latent Neural ODE from Wen, Wang & Metaxas (ECCV 2022).

Continuous-time-inspired dynamics, integrated by semi-implicit Euler:
    dx_i/dt = v_i
    dv_i/dt = k_goal * (v_desired_i - v_i) + F_neighbors + F_obstacles
These are physical 2D state variables, not the 128D learned latent vectors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

WIDTH = 880
HEIGHT = 620
AGENT_RADIUS = 10.0
PALETTE = ((89, 205, 250), (250, 176, 102), (161, 231, 178),
           (195, 162, 251), (252, 128, 163), (246, 218, 120))


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> Vec2:
        return Vec2(self.x / scalar, self.y / scalar)

    def dot(self, other: Vec2) -> float:
        return self.x * other.x + self.y * other.y

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def unit(self) -> Vec2:
        length = self.length()
        return self / length if length > 1e-9 else Vec2(0.0, 0.0)

    def limited(self, limit: float) -> Vec2:
        value = self.length()
        return self * (limit / value) if value > limit > 0 else self


@dataclass
class Agent:
    id: int
    position: Vec2
    goal: Vec2
    velocity: Vec2 = Vec2(0.0, 0.0)
    radius: float = AGENT_RADIUS
    reached: bool = False
    trail: list[Vec2] = field(default_factory=list)

    @property
    def color(self) -> tuple[int, int, int]:
        return PALETTE[(self.id - 1) % len(PALETTE)]


@dataclass
class Obstacle:
    id: int
    position: Vec2
    radius: float
    velocity: Vec2 = Vec2(0.0, 0.0)

    @property
    def moving(self) -> bool:
        return self.velocity.length() > 0.001


@dataclass
class Parameters:
    max_speed: float = 96.0
    avoidance: float = 1.7
    awareness: float = 112.0


class World:
    def __init__(self, seed: int = 7):
        self.random = random.Random(seed)
        self.settings = Parameters()
        self.agents: list[Agent] = []
        self.obstacles: list[Obstacle] = []
        self.t = 0.0
        self.frames = 0
        self.collisions = 0
        self._next_agent = 1
        self._next_obstacle = 1
        self._active_contacts: set[tuple] = set()
        self.reset()

    @staticmethod
    def in_bounds(p: Vec2, padding: float = 0) -> bool:
        return padding <= p.x <= WIDTH - padding and padding <= p.y <= HEIGHT - padding

    @staticmethod
    def clamp_point(p: Vec2, padding: float = 18.0) -> Vec2:
        return Vec2(max(padding, min(WIDTH - padding, p.x)),
                    max(padding, min(HEIGHT - padding, p.y)))

    def reset(self) -> None:
        self.agents.clear()
        self.obstacles.clear()
        self.t = 0.0
        self.frames = 0
        self.collisions = 0
        self._active_contacts.clear()
        self._next_agent = 1
        self._next_obstacle = 1
        self.add_agent(Vec2(95, 110), Vec2(765, 510))
        self.add_agent(Vec2(96, 522), Vec2(772, 118))
        self.add_agent(Vec2(760, 105), Vec2(110, 516))
        self.add_agent(Vec2(140, 324), Vec2(775, 322))
        self.add_obstacle(Vec2(435, 302), 36)
        self.add_obstacle(Vec2(296, 211), 29)
        self.add_obstacle(Vec2(589, 432), 25, moving=True)

    def add_agent(self, p: Vec2, goal: Vec2 | None = None) -> Agent | None:
        p = self.clamp_point(p)
        if any((p - o.position).length() < o.radius + AGENT_RADIUS + 5 for o in self.obstacles):
            return None
        if goal is None:
            gx = WIDTH - p.x if p.x < WIDTH * 0.5 else WIDTH * 0.12
            gy = HEIGHT * self.random.uniform(0.2, 0.8)
            goal = Vec2(gx, gy)
        agent = Agent(self._next_agent, p, self.clamp_point(goal), trail=[p])
        self._next_agent += 1
        self.agents.append(agent)
        return agent

    def add_obstacle(self, p: Vec2, radius: float = 28.0, moving: bool = False) -> Obstacle | None:
        radius = max(12.0, min(65.0, radius))
        if not self.in_bounds(p, radius + 3):
            return None
        v = Vec2(self.random.choice([-1, 1]) * 38.0,
                 self.random.choice([-1, 1]) * 23.0) if moving else Vec2(0, 0)
        o = Obstacle(self._next_obstacle, p, radius, v)
        self._next_obstacle += 1
        self.obstacles.append(o)
        return o

    def set_goal(self, agent_id: int, p: Vec2) -> bool:
        for agent in self.agents:
            if agent.id == agent_id:
                agent.goal = self.clamp_point(p)
                agent.reached = False
                return True
        return False

    def find_agent(self, p: Vec2, distance: float = 22.0) -> Agent | None:
        return min((a for a in self.agents if (a.position - p).length() <= distance),
                   key=lambda a: (a.position - p).length(), default=None)

    def erase_at(self, p: Vec2) -> bool:
        for o in reversed(self.obstacles):
            if (o.position - p).length() <= o.radius + 6:
                self.obstacles.remove(o)
                self._active_contacts.clear()
                return True
        agent = self.find_agent(p, 24.0)
        if agent is not None:
            self.agents.remove(agent)
            self._active_contacts.clear()
            return True
        return False

    def _obstacle_force(self, pos: Vec2, vel: Vec2, goal: Vec2,
                        obs_pos: Vec2, obs_vel: Vec2, radius: float,
                        identity: int) -> Vec2:
        relative = obs_pos - pos
        distance = max(relative.length(), 0.0001)
        clearance = distance - radius - AGENT_RADIUS
        awareness = self.settings.awareness
        force = Vec2(0, 0)
        if clearance < awareness:
            weight = max(0.0, 1.0 - max(0.0, clearance) / awareness)
            away = (pos - obs_pos).unit()
            if away.length() < 0.1:
                away = Vec2(1, 0)
            force = away * (240 * self.settings.avoidance * weight * weight)

        # Predict imminent crossing: steer tangentially rather than only
        # braking directly in front of an obstacle.
        motion = vel if vel.length() > 8 else (goal - pos).unit() * self.settings.max_speed
        forward = motion.unit()
        along = relative.dot(forward)
        lateral = (relative - forward * along).length()
        horizon = min(awareness * 1.35, max(45.0, motion.length() * 1.1))
        if 0 < along < horizon and lateral < radius + AGENT_RADIUS + 21:
            tangent = Vec2(-forward.y, forward.x)
            side = (pos - obs_pos).dot(tangent)
            if abs(side) < 3:
                side = 1 if identity % 2 else -1
            tangential_weight = (1.0 - along / horizon) * (
                1 - lateral / (radius + AGENT_RADIUS + 21))
            force += tangent * (math.copysign(1, side) * 275 * self.settings.avoidance * tangential_weight)
        return force

    def step(self, dt: float) -> None:
        """Evolve simulation by dt seconds; only call when unpaused."""
        if dt <= 0:
            return
        dt = min(dt, 1 / 20)  # Avoid huge jumps when OS window is dragged.
        self.t += dt
        self.frames += 1
        for obs in self.obstacles:
            if not obs.moving:
                continue
            p = obs.position + obs.velocity * dt
            vx, vy = obs.velocity.x, obs.velocity.y
            if p.x < obs.radius + 6 or p.x > WIDTH - obs.radius - 6:
                vx = -vx
            if p.y < obs.radius + 6 or p.y > HEIGHT - obs.radius - 6:
                vy = -vy
            obs.velocity = Vec2(vx, vy)
            obs.position = self.clamp_point(obs.position + obs.velocity * dt,
                                            obs.radius + 6)

        snapshot = [(a.position, a.velocity) for a in self.agents]
        accelerations: list[Vec2] = []
        for i, agent in enumerate(self.agents):
            p, v = snapshot[i]
            to_goal = agent.goal - p
            goal_distance = to_goal.length()
            wanted_speed = min(self.settings.max_speed, goal_distance * 2.1)
            desired = to_goal.unit() * wanted_speed
            force = (desired - v) * 2.7
            for obs in self.obstacles:
                force += self._obstacle_force(p, v, agent.goal, obs.position,
                                              obs.velocity, obs.radius, agent.id)
            for j, other in enumerate(self.agents):
                if j == i:
                    continue
                other_p, other_v = snapshot[j]
                # Predict neighbors a short interval ahead in the same spirit
                # as collision anticipation. Still NOT a trained social term.
                future_other = other_p + other_v * 0.26
                force += self._obstacle_force(p, v, agent.goal, future_other,
                                              other_v, other.radius, agent.id + other.id)
            accelerations.append(force.limited(520.0))

        for agent, acc in zip(self.agents, accelerations):
            agent.velocity = (agent.velocity + acc * dt).limited(self.settings.max_speed)
            new_pos = agent.position + agent.velocity * dt
            if new_pos.x < agent.radius + 4 or new_pos.x > WIDTH - agent.radius - 4:
                agent.velocity = Vec2(0, agent.velocity.y)
            if new_pos.y < agent.radius + 4 or new_pos.y > HEIGHT - agent.radius - 4:
                agent.velocity = Vec2(agent.velocity.x, 0)
            agent.position = self.clamp_point(new_pos, agent.radius + 4)
            agent.reached = (agent.position - agent.goal).length() < 12.0
            if self.frames % 3 == 0:
                agent.trail.append(agent.position)
                if len(agent.trail) > 340:
                    del agent.trail[:len(agent.trail) - 340]
        self._measure_contacts()

    def _measure_contacts(self) -> None:
        now = set()
        for a in self.agents:
            for o in self.obstacles:
                if (a.position - o.position).length() < a.radius + o.radius:
                    now.add(("ao", a.id, o.id))
        for i, a in enumerate(self.agents):
            for b in self.agents[i + 1:]:
                if (a.position - b.position).length() < a.radius + b.radius:
                    now.add(("aa", min(a.id, b.id), max(a.id, b.id)))
        self.collisions += len(now - self._active_contacts)
        self._active_contacts = now

    @property
    def reached_count(self) -> int:
        return sum(a.reached for a in self.agents)

    @property
    def active_contacts(self) -> int:
        return len(self._active_contacts)

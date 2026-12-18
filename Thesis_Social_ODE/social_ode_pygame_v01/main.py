"""Run the interactive Social ODE-inspired steering simulation.

Install requirements with:  python -m pip install -r requirements.txt
Start with:               python main.py
"""

try:
    import pygame
except ImportError as exc:
    raise SystemExit(
        "Pygame is not installed. Run: python -m pip install -r requirements.txt"
    ) from exc

from engine import AGENT_RADIUS, HEIGHT, WIDTH, Vec2, World
import math

SCREEN_W, SCREEN_H = 1280, 800
MAP = pygame.Rect(22, 100, WIDTH, HEIGHT)
PANEL = pygame.Rect(924, 100, 334, 620)
FPS = 60

BG = (11, 17, 28)
SURFACE = (20, 31, 47)
PANEL_BG = (24, 36, 54)
ELEVATED = (33, 49, 71)
BORDER = (53, 72, 96)
TEXT = (237, 244, 251)
MUTED = (147, 167, 191)
FAINT = (99, 123, 150)
ACCENT = (84, 199, 243)
GREEN = (103, 221, 176)
RED = (240, 116, 130)
YELLOW = (246, 201, 112)

TOOLS = [
    ("agent", "1  Agent"),
    ("static", "2  Obstacle"),
    ("moving", "3  Moving"),
    ("goal", "4  Goal"),
    ("erase", "5  Erase"),
    ("select", "6  Select"),
]


def xy(v: Vec2) -> tuple[int, int]:
    return int(v.x + MAP.x), int(v.y + MAP.y)


def draw_dashed_line(surface: pygame.Surface, start, end, color, width=1, dash=9, gap=7):
    x1, y1 = start
    x2, y2 = end
    distance = math.hypot(x2 - x1, y2 - y1)
    if distance <= 1:
        return
    ux, uy = (x2 - x1) / distance, (y2 - y1) / distance
    offset = 0.0
    while offset < distance:
        stop = min(offset + dash, distance)
        pygame.draw.line(surface, color,
                         (int(x1 + ux * offset), int(y1 + uy * offset)),
                         (int(x1 + ux * stop), int(y1 + uy * stop)), width)
        offset += dash + gap


def blend(a, b, factor: float):
    return tuple(int(x + (y - x) * max(0.0, min(1.0, factor))) for x, y in zip(a, b))


class UI:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Social ODE Lab | Interactive Trajectory Simulator • Prototype v0.1")
        self.surface = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        self.clock = pygame.time.Clock()
        self.f_s = pygame.font.SysFont("dejavusans", 12)
        self.f_m = pygame.font.SysFont("dejavusans", 14)
        self.f_b = pygame.font.SysFont("dejavusans", 14, bold=True)
        self.f_h = pygame.font.SysFont("dejavusans", 21, bold=True)
        self.f_n = pygame.font.SysFont("dejavusans", 26, bold=True)
        self.world = World()
        self.tool = "select"
        self.running = True
        self.show_trails = True
        self.show_guides = True
        self.help_open = False
        self.selected_id = 1
        self.spawn_radius = 28
        self.drag_slider = None
        self.toast = "Click an agent to select it. Right-click anywhere to assign its goal."
        self.toast_until = pygame.time.get_ticks() + 4400
        self.buttons = {}
        self.sliders = {}
        self._layout()

    def _layout(self):
        start_x, col_w, gap = PANEL.x + 16, 143, 11
        for idx, (key, _) in enumerate(TOOLS):
            row, col = divmod(idx, 2)
            self.buttons[key] = pygame.Rect(start_x + col * (col_w + gap), 255 + row * 50,
                                             col_w, 40)
        self.buttons["pause"] = pygame.Rect(start_x, 432, 143, 40)
        self.buttons["reset"] = pygame.Rect(start_x + 154, 432, 143, 40)
        for name, y in [("max_speed", 521), ("avoidance", 579), ("awareness", 637)]:
            self.sliders[name] = pygame.Rect(PANEL.x + 19, y, 291, 18)

    def selected(self):
        return next((a for a in self.world.agents if a.id == self.selected_id), None)

    def notify(self, text: str, ms=2400):
        self.toast = text
        self.toast_until = pygame.time.get_ticks() + ms

    def action(self, action: str):
        if action in dict(TOOLS):
            self.tool = action
            self.notify(f"{action.title()} tool active")
        elif action == "pause":
            self.running = not self.running
            self.notify("Simulation running" if self.running else "Simulation paused")
        elif action == "reset":
            self.world.reset()
            self.selected_id = 1
            self.notify("Default scenario restored")

    def change_slider(self, name, mouse_x):
        bounds = {"max_speed": (35.0, 180.0), "avoidance": (0.0, 4.0),
                  "awareness": (45.0, 205.0)}
        lo, hi = bounds[name]
        bar = self.sliders[name]
        t = max(0.0, min(1.0, (mouse_x - bar.x) / bar.width))
        setattr(self.world.settings, name, lo + t * (hi - lo))

    def local(self, screen_p):
        return Vec2(float(screen_p[0] - MAP.x), float(screen_p[1] - MAP.y))

    def map_click(self, screen_p, button):
        p = self.local(screen_p)
        if button == 3:
            a = self.selected()
            if a is None:
                self.notify("Select an agent first (key 6)")
            else:
                self.world.set_goal(a.id, p)
                self.notify(f"New target assigned to Agent {a.id}")
            return
        if button != 1:
            return
        if self.tool == "agent":
            new_agent = self.world.add_agent(p)
            if new_agent:
                self.selected_id = new_agent.id
                self.notify(f"Agent {new_agent.id} created. Right-click to set destination.")
            else:
                self.notify("Can't spawn an agent inside an obstacle")
        elif self.tool in ("static", "moving"):
            new_obstacle = self.world.add_obstacle(p, self.spawn_radius,
                                                    moving=self.tool == "moving")
            self.notify("Obstacle added while simulation is running" if new_obstacle else
                        "Obstacle too close to map boundary")
        elif self.tool == "goal":
            a = self.selected()
            if a:
                self.world.set_goal(a.id, p)
                self.notify(f"Agent {a.id} destination updated")
            else:
                self.notify("Select an agent first")
        elif self.tool == "erase":
            found = self.world.erase_at(p)
            if self.selected() is None and self.world.agents:
                self.selected_id = self.world.agents[0].id
            self.notify("Object removed" if found else "No object at this position")
        else:
            a = self.world.find_agent(p, 26.0)
            if a:
                self.selected_id = a.id
                self.notify(f"Agent {a.id} selected")

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            keymap = {pygame.K_1: "agent", pygame.K_2: "static", pygame.K_3: "moving",
                      pygame.K_4: "goal", pygame.K_5: "erase", pygame.K_6: "select"}
            if event.key in keymap:
                self.action(keymap[event.key])
            elif event.key == pygame.K_SPACE:
                self.action("pause")
            elif event.key == pygame.K_r:
                self.action("reset")
            elif event.key == pygame.K_t:
                self.show_trails = not self.show_trails
            elif event.key == pygame.K_p:
                self.show_guides = not self.show_guides
            elif event.key == pygame.K_h:
                self.help_open = not self.help_open
            elif event.key == pygame.K_ESCAPE:
                self.help_open = False
                self.tool = "select"
            elif event.key == pygame.K_TAB and self.world.agents:
                ids = [a.id for a in self.world.agents]
                self.selected_id = ids[(ids.index(self.selected_id) + 1) % len(ids)] \
                    if self.selected_id in ids else ids[0]
            elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                self.spawn_radius = max(12, self.spawn_radius - 4)
            elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
                self.spawn_radius = min(65, self.spawn_radius + 4)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if self.help_open:
                self.help_open = False
                return
            if event.button in (4, 5):
                self.spawn_radius = max(12, min(65, self.spawn_radius + (4 if event.button == 4 else -4)))
                return
            if event.button == 1:
                for name, rect in self.buttons.items():
                    if rect.collidepoint(event.pos):
                        self.action(name)
                        return
                for name, rect in self.sliders.items():
                    touch = rect.inflate(0, 20)
                    if touch.collidepoint(event.pos):
                        self.drag_slider = name
                        self.change_slider(name, event.pos[0])
                        return
            if MAP.collidepoint(event.pos):
                self.map_click(event.pos, event.button)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.drag_slider = None
        elif event.type == pygame.MOUSEMOTION and self.drag_slider:
            self.change_slider(self.drag_slider, event.pos[0])
        elif event.type == pygame.MOUSEWHEEL:
            if MAP.collidepoint(pygame.mouse.get_pos()):
                self.spawn_radius = max(12, min(65, self.spawn_radius + event.y * 4))

    def write(self, value, x, y, *, color=TEXT, font=None, right=False):
        obj = (font or self.f_m).render(str(value), True, color)
        rect = obj.get_rect()
        if right:
            rect.topright = (x, y)
        else:
            rect.topleft = (x, y)
        self.surface.blit(obj, rect)
        return rect

    def card(self, rect, color=SURFACE, radius=12, outline=BORDER, width=1):
        pygame.draw.rect(self.surface, color, rect, border_radius=radius)
        if outline:
            pygame.draw.rect(self.surface, outline, rect, width, border_radius=radius)

    def header(self):
        self.write("SOCIAL ODE", 23, 17, font=self.f_h)
        self.write("LAB", 179, 18, color=ACCENT, font=self.f_h)
        self.write("INTERACTIVE MULTI-AGENT TRAJECTORY SIMULATOR", 24, 48,
                   color=MUTED, font=self.f_s)
        self.card(pygame.Rect(994, 19, 264, 44), color=SURFACE, radius=12)
        pygame.draw.circle(self.surface, GREEN if self.running else YELLOW, (1012, 41), 5)
        self.write("LIVE SIMULATION" if self.running else "PAUSED", 1026, 32,
                   color=GREEN if self.running else YELLOW, font=self.f_b)
        self.write("V0.1", 1237, 34, color=MUTED, font=self.f_s, right=True)

    def map_background(self):
        self.card(MAP, color=SURFACE, radius=13)
        clip_prev = self.surface.get_clip()
        self.surface.set_clip(MAP.inflate(-2, -2))
        for xx in range(MAP.left + 29, MAP.right, 40):
            pygame.draw.line(self.surface, (29, 44, 63), (xx, MAP.y + 2), (xx, MAP.bottom - 2))
        for yy in range(MAP.top + 20, MAP.bottom, 40):
            pygame.draw.line(self.surface, (29, 44, 63), (MAP.x + 2, yy), (MAP.right - 2, yy))
        for xx in range(MAP.left + 69, MAP.right, 200):
            pygame.draw.line(self.surface, (37, 55, 74), (xx, MAP.y + 2), (xx, MAP.bottom - 2))
        for yy in range(MAP.top + 100, MAP.bottom, 200):
            pygame.draw.line(self.surface, (37, 55, 74), (MAP.x + 2, yy), (MAP.right - 2, yy))
        self.surface.set_clip(clip_prev)
        self.write("SIMULATION SPACE  /  880 × 620", MAP.x + 18, MAP.y + 15,
                   font=self.f_s, color=FAINT)
        self.write("WORLD COORDINATES • 2D", MAP.right - 18, MAP.y + 15,
                   font=self.f_s, color=FAINT, right=True)

    def draw_paths(self):
        for agent in self.world.agents:
            origin = xy(agent.position)
            target = xy(agent.goal)
            c = agent.color
            if self.show_guides:
                draw_dashed_line(self.surface, origin, target, blend(c, SURFACE, 0.65),
                                 dash=5, gap=10)
            if self.show_trails and len(agent.trail) > 1:
                for i in range(1, len(agent.trail)):
                    intensity = 0.25 + 0.75 * (i / len(agent.trail))
                    pygame.draw.line(self.surface, blend(SURFACE, c, intensity),
                                     xy(agent.trail[i - 1]), xy(agent.trail[i]), 2)
            selected = agent.id == self.selected_id
            pygame.draw.circle(self.surface, blend(c, SURFACE, 0.45), target, 13, 1)
            pygame.draw.circle(self.surface, c if selected else blend(c, SURFACE, 0.2), target, 5, 2)
            pygame.draw.line(self.surface, c, (target[0] - 5, target[1]),
                             (target[0] + 5, target[1]), 1)
            pygame.draw.line(self.surface, c, (target[0], target[1] - 5),
                             (target[0], target[1] + 5), 1)

    def draw_obstacles(self):
        for obs in self.world.obstacles:
            p = xy(obs.position)
            c = (242, 154, 113) if obs.moving else (245, 119, 137)
            pygame.draw.circle(self.surface, blend(SURFACE, c, 0.15), p,
                               int(obs.radius + 17))
            pygame.draw.circle(self.surface, blend(SURFACE, c, 0.28), p,
                               int(obs.radius + 8), 1)
            pygame.draw.circle(self.surface, blend(SURFACE, c, 0.34), p, int(obs.radius))
            pygame.draw.circle(self.surface, c, p, int(obs.radius), 2)
            pygame.draw.line(self.surface, blend(c, TEXT, 0.4),
                             (p[0] - 8, p[1] - 8), (p[0] + 8, p[1] + 8), 2)
            pygame.draw.line(self.surface, blend(c, TEXT, 0.4),
                             (p[0] + 8, p[1] - 8), (p[0] - 8, p[1] + 8), 2)
            if obs.moving:
                direction = obs.velocity.unit()
                tip = (int(p[0] + direction.x * (obs.radius + 22)),
                       int(p[1] + direction.y * (obs.radius + 22)))
                pygame.draw.line(self.surface, c, p, tip, 2)
                pygame.draw.circle(self.surface, c, tip, 3)

    def draw_agents(self):
        for agent in self.world.agents:
            p = xy(agent.position)
            c = agent.color
            selected = self.selected_id == agent.id
            direction = agent.velocity.unit()
            if direction.length() < 0.02:
                direction = (agent.goal - agent.position).unit()
            if direction.length() < 0.02:
                direction = Vec2(1, 0)
            side = Vec2(-direction.y, direction.x)
            if selected:
                pygame.draw.circle(self.surface, blend(c, SURFACE, 0.3), p, 20, 2)
                pygame.draw.circle(self.surface, blend(c, SURFACE, 0.75), p,
                                   int(self.world.settings.awareness), 1)
            front = agent.position + direction * 15
            left = agent.position - direction * 10 + side * 8
            rear = agent.position - direction * 6
            right = agent.position - direction * 10 - side * 8
            polygon = [xy(v) for v in (front, left, rear, right)]
            pygame.draw.polygon(self.surface, c, polygon)
            pygame.draw.polygon(self.surface, blend(c, TEXT, 0.5), polygon, 1)
            pygame.draw.circle(self.surface, SURFACE, p, 4)
            self.write(f"{agent.id:02d}", p[0] + 15, p[1] - 20,
                       color=c if selected else MUTED, font=self.f_s)
            if agent.reached:
                self.write("GOAL", p[0] + 14, p[1] + 7, color=GREEN, font=self.f_s)

    def tool_preview(self):
        mouse = pygame.mouse.get_pos()
        if not MAP.collidepoint(mouse):
            return
        if self.tool in ("static", "moving"):
            color = (245, 152, 108) if self.tool == "moving" else RED
            pygame.draw.circle(self.surface, color, mouse, self.spawn_radius, 1)
            pygame.draw.circle(self.surface, color, mouse, 3)
        elif self.tool == "agent":
            pygame.draw.circle(self.surface, ACCENT, mouse, int(AGENT_RADIUS) + 5, 1)
        elif self.tool == "goal":
            pygame.draw.circle(self.surface, GREEN, mouse, 10, 1)
        elif self.tool == "erase":
            pygame.draw.circle(self.surface, RED, mouse, 20, 1)

    def map_overlays(self):
        y = MAP.bottom - 46
        self.card(pygame.Rect(MAP.x + 14, y - 8, 461, 39),
                  color=(27, 41, 58), radius=10, outline=None)
        pygame.draw.line(self.surface, ACCENT, (MAP.x + 28, y + 10), (MAP.x + 55, y + 10), 2)
        self.write("trace", MAP.x + 63, y + 3, color=MUTED, font=self.f_s)
        draw_dashed_line(self.surface, (MAP.x + 121, y + 10), (MAP.x + 148, y + 10), FAINT)
        self.write("goal guide", MAP.x + 154, y + 3, color=MUTED, font=self.f_s)
        pygame.draw.circle(self.surface, RED, (MAP.x + 281, y + 10), 6, 2)
        self.write("static", MAP.x + 294, y + 3, color=MUTED, font=self.f_s)
        pygame.draw.circle(self.surface, YELLOW, (MAP.x + 377, y + 10), 6, 2)
        self.write("moving", MAP.x + 390, y + 3, color=MUTED, font=self.f_s)
        if pygame.time.get_ticks() < self.toast_until:
            size = self.f_s.size(self.toast)[0]
            toast_rect = pygame.Rect(MAP.right - min(size + 32, 580) - 12,
                                    MAP.bottom - 45, min(size + 32, 580), 29)
            self.card(toast_rect, color=(40, 61, 82), outline=None, radius=8)
            self.write(self.toast, toast_rect.x + 12, toast_rect.y + 7,
                       color=TEXT, font=self.f_s)

    def draw_button(self, rect: pygame.Rect, label: str, *, active=False, tint=ACCENT):
        hover = rect.collidepoint(pygame.mouse.get_pos())
        base = blend(ELEVATED, tint, 0.18) if active else (40, 57, 77) if hover else ELEVATED
        pygame.draw.rect(self.surface, base, rect, border_radius=9)
        pygame.draw.rect(self.surface, tint if active else BORDER, rect, 1, border_radius=9)
        rendered = self.f_m.render(label, True, TEXT if active else MUTED)
        self.surface.blit(rendered, rendered.get_rect(center=rect.center))

    def draw_slider(self, name, title, low, high, val, display):
        bar = self.sliders[name]
        self.write(title, bar.x, bar.y - 24, color=MUTED, font=self.f_s)
        self.write(display, bar.right, bar.y - 25, color=TEXT, font=self.f_b, right=True)
        yy = bar.y + bar.height // 2
        pygame.draw.line(self.surface, BORDER, (bar.x, yy), (bar.right, yy), 5)
        k = max(0.0, min(1.0, (val - low) / (high - low)))
        cur_x = bar.x + int(bar.width * k)
        pygame.draw.line(self.surface, ACCENT, (bar.x, yy), (cur_x, yy), 5)
        pygame.draw.circle(self.surface, BG, (cur_x, yy), 9)
        pygame.draw.circle(self.surface, ACCENT, (cur_x, yy), 7)

    def panel(self):
        self.card(PANEL, color=PANEL_BG, radius=14)
        lx = PANEL.x + 17
        self.write("OVERVIEW", lx, 118, font=self.f_s, color=FAINT)
        self.write("SCENARIO 01", PANEL.right - 18, 118, font=self.f_s,
                   color=FAINT, right=True)
        stats = [("TIME", f"{self.world.t:05.1f}s", ACCENT),
                 ("AGENTS", str(len(self.world.agents)), TEXT),
                 ("COLLISIONS", str(self.world.collisions), RED if self.world.collisions else TEXT)]
        for i, (title, val, c) in enumerate(stats):
            r = pygame.Rect(lx + i * 103, 144, 94, 67)
            self.card(r, color=(30, 46, 66), radius=10, outline=None)
            self.write(title, r.x + 9, r.y + 9, color=MUTED, font=self.f_s)
            self.write(val, r.x + 9, r.y + 27, color=c, font=self.f_n)
        self.write("TOOLS", lx, 230, font=self.f_s, color=FAINT)
        for key, label in TOOLS:
            self.draw_button(self.buttons[key], label, active=key == self.tool)
        self.write("SIMULATION", lx, 409, font=self.f_s, color=FAINT)
        self.draw_button(self.buttons["pause"], "Pause  [SPACE]" if self.running else "Play  [SPACE]",
                         active=self.running, tint=GREEN)
        self.draw_button(self.buttons["reset"], "Reset  [R]")
        self.write("BEHAVIOR PARAMETERS", lx, 492, font=self.f_s, color=FAINT)
        self.draw_slider("max_speed", "Maximum speed", 35, 180,
                         self.world.settings.max_speed, f"{self.world.settings.max_speed:.0f} px/s")
        self.draw_slider("avoidance", "Avoidance strength", 0, 4,
                         self.world.settings.avoidance, f"{self.world.settings.avoidance:.2f}x")
        self.draw_slider("awareness", "Detection radius", 45, 205,
                         self.world.settings.awareness, f"{self.world.settings.awareness:.0f} px")
        pygame.draw.line(self.surface, BORDER, (lx, 663), (PANEL.right - 17, 663))
        a = self.selected()
        if a:
            self.write(f"SELECTED  /  AGENT {a.id:02d}", lx, 672, color=a.color, font=self.f_s)
            self.write(f"Position: ({a.position.x:.0f}, {a.position.y:.0f})", lx, 693,
                       color=MUTED, font=self.f_s)
            self.write(f"Velocity: {a.velocity.length():.1f} px/s", PANEL.right - 15, 693,
                       color=MUTED, font=self.f_s, right=True)
        else:
            self.write("SELECTED  /  NONE", lx, 683, color=FAINT, font=self.f_s)

    def footer(self):
        self.write("1–6  TOOLS", 23, 740, font=self.f_b, color=TEXT)
        self.write("RIGHT CLICK  SET GOAL", 157, 740, font=self.f_b, color=TEXT)
        self.write("T  TRACES", 367, 740, font=self.f_b, color=TEXT)
        self.write("P  GUIDES", 480, 740, font=self.f_b, color=TEXT)
        self.write("H  HELP", 599, 740, font=self.f_b, color=TEXT)
        self.write("SCROLL  OBSTACLE SIZE", 704, 740, font=self.f_b, color=TEXT)
        self.write("Prototype only • Heuristic 2D dynamics, not yet a trained Neural ODE",
                   23, 770, font=self.f_s, color=FAINT)
        self.write(f"{self.clock.get_fps():.0f} FPS", 1257, 768,
                   color=FAINT, font=self.f_s, right=True)

    def help_dialog(self):
        veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        veil.fill((3, 9, 18, 208))
        self.surface.blit(veil, (0, 0))
        r = pygame.Rect(304, 147, 673, 476)
        self.card(r, PANEL_BG, radius=18)
        self.write("Controls & model scope", r.x + 24, r.y + 22, font=self.f_h)
        entries = [
            ("1", "Add agent", "Click map to spawn; a destination is assigned automatically."),
            ("2 / 3", "Add obstacle", "Click map. Key 3 creates a moving obstacle."),
            ("4", "Goal", "Click map to change the selected agent's destination."),
            ("5 / 6", "Erase / Select", "Click objects to erase or select an agent."),
            ("Right click", "Assign goal", "Fast way to change the selected agent's destination."),
            ("Space / R", "Pause / Reset", "Pause or resume time; load the sample scenario."),
            ("T / P", "Traces / Guides", "Toggle actual motion traces and straight-to-goal guides."),
            ("Mouse wheel", "Obstacle radius", "Adjust the radius of the next obstacle to be placed."),
        ]
        for idx, (key, label, desc) in enumerate(entries):
            yy = r.y + 70 + idx * 40
            self.write(key, r.x + 24, yy, color=ACCENT, font=self.f_b)
            self.write(label, r.x + 145, yy, color=TEXT, font=self.f_b)
            self.write(desc, r.x + 145, yy + 19, color=MUTED, font=self.f_s)
        pygame.draw.line(self.surface, BORDER, (r.x + 24, r.bottom - 62),
                         (r.right - 24, r.bottom - 62))
        self.write("Physics-inspired baseline, NOT the latent Social ODE model from the paper.",
                   r.x + 24, r.bottom - 51, color=YELLOW, font=self.f_s)
        self.write("Press H, ESC, or click to close", r.x + 24, r.bottom - 26,
                   color=FAINT, font=self.f_s)

    def draw(self):
        self.surface.fill(BG)
        self.header()
        self.map_background()
        self.draw_paths()
        self.draw_obstacles()
        self.draw_agents()
        self.tool_preview()
        self.map_overlays()
        self.panel()
        self.footer()
        if self.help_open:
            self.help_dialog()
        pygame.display.flip()

    def run(self):
        alive = True
        while alive:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    alive = False
                    break
                self.handle(event)
            if alive:
                if self.running and not self.help_open:
                    self.world.step(dt)
                self.draw()
        pygame.quit()


if __name__ == "__main__":
    UI().run()

import unittest
from engine import World, Vec2, WIDTH, HEIGHT


class EngineTests(unittest.TestCase):
    def test_default_world(self):
        w = World()
        self.assertEqual(len(w.agents), 4)
        self.assertEqual(len(w.obstacles), 3)
        self.assertEqual(w.collisions, 0)

    def test_step_and_movement(self):
        w = World()
        before = [a.position for a in w.agents]
        for _ in range(120):
            w.step(1 / 60)
        self.assertAlmostEqual(w.t, 2.0, places=5)
        self.assertTrue(any(a.position != old for a, old in zip(w.agents, before)))
        self.assertTrue(all(0 <= a.position.x <= WIDTH and 0 <= a.position.y <= HEIGHT for a in w.agents))
        self.assertTrue(all(a.velocity.length() <= w.settings.max_speed + 0.0001 for a in w.agents))

    def test_agent_and_goal(self):
        w = World()
        a = w.add_agent(Vec2(150, 560), Vec2(760, 560))
        self.assertIsNotNone(a)
        self.assertTrue(w.set_goal(a.id, Vec2(400, 100)))
        self.assertEqual(a.goal, Vec2(400, 100))
        self.assertIs(w.find_agent(a.position), a)

    def test_obstacle_and_erase(self):
        w = World()
        o = w.add_obstacle(Vec2(700, 300), 28)
        self.assertIsNotNone(o)
        self.assertTrue(w.erase_at(Vec2(700, 300)))
        self.assertNotIn(o, w.obstacles)

    def test_reset(self):
        w = World()
        w.step(0.04)
        w.add_agent(Vec2(50, 280))
        w.reset()
        self.assertEqual(len(w.agents), 4)
        self.assertEqual(w.t, 0)
        self.assertEqual(w.collisions, 0)

    def test_moving_obstacle_bounce(self):
        w = World()
        o = w.add_obstacle(Vec2(840, 230), 20, moving=True)
        self.assertIsNotNone(o)
        for _ in range(240):
            w.step(1 / 60)
        self.assertTrue(w.in_bounds(o.position, o.radius))

    def test_long_simulation_finite(self):
        w = World()
        for _ in range(2000):
            w.step(1 / 60)
        for a in w.agents:
            self.assertTrue(0 <= a.position.x <= WIDTH)
            self.assertTrue(0 <= a.position.y <= HEIGHT)
            self.assertTrue(a.velocity.length() <= w.settings.max_speed + 1e-6)
        self.assertGreater(w.t, 30)


if __name__ == '__main__':
    unittest.main()

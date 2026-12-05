"""The hall as an environment for reinforcement learning: the simulator's engine without window and without ROS.

    hall = Hall("course", seed=1)
    angles, ranges = hall.reset(rng)                       # a random free start pose
    angles, ranges, crashed = hall.step(vx, omega)         # drive DT s with this command, then scan
    goal = hall.random_goal(rng)                           # task 4: a free point at least 2 m away

It is the same physics as the simulator with ROS (the robot's mass, the wheels, the walls), only stepped as fast
as the computer can: about 200 times faster than real time. Two things are cheaper than in the window: 36 beams
instead of 360 (the state of the robot needs no more), and one scan per action instead of 20 per second.
"""
import math
import random

from . import paths
from .scan import arrays

DT = 0.2                    # s per action: the robot decides 5 times per second
BEAMS = 36                  # beams of the training scan; ROS has 360, the state is the same
RANGE_MAX = 4.0             # m: farther is "far" anyway
CLEAR = 0.6                 # m from the nearest wall or pillar to a start pose or a goal
REACH = 0.4                 # m: a goal closer than this is reached
WORLDS = {                  # name: (config of this lab, world file of this lab or None = the simulator's own)
    "course": ("course.json", "course.txt"),
    "rooms": ("rooms.json", None),
}


class Hall:
    """One robot in one hall of the simulator, one action every DT seconds."""

    def __init__(self, world="course", seed=1, beams=BEAMS):
        paths.use_simulator()
        from mecanum_lab.engine import SimEngine
        from mecanum_lab.types import load_config
        from mecanum_lab.worlds import load_world
        config, grid = WORLDS[world]
        cfg = load_config(paths.lab_file("config", config),
                          {"gui": False, "rate": 25, "debug_truth": False,
                           "lidar": {"beams": beams, "range_max": RANGE_MAX, "rate": 0.001}})
        name = paths.lab_file("worlds", grid) if grid else cfg["world"]
        self.engine = SimEngine(load_world(name, cfg=cfg), cfg, seed=seed)
        self.robot = self.engine.spawn("rl", "mecanum")
        self.world = self.engine.world
        self.steps = 0

    def scan(self):
        """(angles, ranges) of a scan at the robot's pose now."""
        s = self.engine._lidar.scan(self.robot.pose)
        return arrays(s.angle_min, s.angle_increment, s.ranges, RANGE_MAX)

    def pose(self):
        p = self.robot.pose
        return p.x, p.y, p.theta

    def clearance(self, x, y) -> float:
        """m from (x, y) to the nearest wall or pillar; 0 inside one."""
        best = math.inf
        for w in self.world.walls:
            dx = max(w.x0 - x, 0.0, x - w.x1)
            dy = max(w.y0 - y, 0.0, y - w.y1)
            best = min(best, math.hypot(dx, dy))
        for c in self.world.circles or []:
            best = min(best, max(math.hypot(c.x - x, c.y - y) - c.r, 0.0))
        return best

    def put(self, x, y, theta):
        """Put the robot down at (x, y), heading theta, standing still, no contact."""
        from mecanum_lab.types import Pose, Twist
        chassis = self.robot.chassis
        chassis.pose = Pose(x, y, theta)
        chassis.reset_motion()
        chassis.contacts = 0
        self.robot.pose = Pose(x, y, theta)
        self.engine.set_cmd_vel("rl", Twist(0.0, 0.0, 0.0))

    def free_point(self, rng):
        """A random point of the hall at least CLEAR from every wall and pillar."""
        wide, high = self.world.size
        while True:
            x, y = rng.uniform(0.0, wide), rng.uniform(0.0, high)
            if self.clearance(x, y) >= CLEAR:
                return x, y

    def random_goal(self, rng, at_least=2.0):
        """Task 4: a free point at least `at_least` m from the robot."""
        while True:
            goal = self.free_point(rng)
            if self.distance(goal) >= at_least:
                return goal

    def distance(self, goal):
        """m from the robot to the point `goal` (x, y)."""
        x, y, _ = self.pose()
        return math.hypot(goal[0] - x, goal[1] - y)

    def reset(self, rng=None, pose=None):
        """A new episode: the robot at `pose` (x, y, theta), or at a random free pose; returns the first scan."""
        rng = rng or random.Random()
        if pose is None:
            pose = (*self.free_point(rng), rng.uniform(-math.pi, math.pi))
        self.put(*pose)
        self.steps = 0
        return self.scan()

    def step(self, vx, omega):
        """Drive DT s with (vx in m/s, omega in rad/s); (angles, ranges, crashed): the scan after it, and
        whether the robot touched a wall or a pillar on the way."""
        from mecanum_lab.types import Twist
        self.engine.set_cmd_vel("rl", Twist(float(vx), 0.0, float(omega)))
        self.engine.step(DT)
        self.engine.drain()
        self.steps += 1
        angles, ranges = self.scan()
        return angles, ranges, self.robot.chassis.contacts > 0

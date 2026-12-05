#!/usr/bin/env python3
"""Task 3: the Q table you trained drives the robot in the simulator, with ROS.

    ros2 launch ohm_reinforcement_learning rl.launch.py                     # terminal 1: the course
    ros2 run ohm_reinforcement_learning drive_node.py                       # terminal 2
    ros2 run ohm_reinforcement_learning drive_node.py --ros-args -p table:=alive

The node is given. Five times a second it takes the newest scan, makes the state with your state()
(robot_mdp.py), and sends the action with the largest Q to the robot. The scan of the simulator has 360 beams and
comes 20 times a second; the training had 36 beams, one per action. The state is the same: three distances.

Parameters:
    robot     muster          topics /<robot>/scan, /<robot>/cmd_vel, /<robot>/rl/info
    table     course          runs/q_<table>.npy, as train.py --name wrote it
    epsilon   0.0             a random action with this probability (0: always the best one)
    rate      5.0             decisions per second; the training made 5 (one action = 0.2 s)
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))           # student/, also via the installed symlink
for path in (HERE, os.path.dirname(HERE)):                    # your files, then the package next door
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np                                            # noqa: E402
import rclpy                                                  # noqa: E402
from geometry_msgs.msg import Twist                           # noqa: E402
from rclpy.executors import ExternalShutdownException         # noqa: E402
from rclpy.node import Node                                   # noqa: E402
from rclpy.parameter import Parameter                         # noqa: E402
from sensor_msgs.msg import LaserScan                         # noqa: E402
from std_msgs.msg import String                               # noqa: E402

import gridworld                                              # noqa: E402
import robot_mdp                                              # noqa: E402
from ohm_reinforcement_learning import paths                  # noqa: E402
from ohm_reinforcement_learning.scan import arrays            # noqa: E402

PARAMETERS = {"robot": "muster", "table": "course", "epsilon": 0.0, "rate": 5.0}


class DriveNode(Node):

    def __init__(self, q):
        super().__init__("drive", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.p = {name: self.declare_parameter(name, value).value for name, value in PARAMETERS.items()}
        robot = self.p["robot"]
        self.q, self.scan, self.run = q, None, time.time()
        self.rng = np.random.default_rng()
        self.said, self.last = 0.0, None
        self.cmd = self.create_publisher(Twist, f"/{robot}/cmd_vel", 10)
        self.info = self.create_publisher(String, f"/{robot}/rl/info", 10)
        self.create_subscription(LaserScan, f"/{robot}/scan", self.on_scan, 10)
        self.create_timer(1.0 / float(self.p["rate"]), self.decide)
        self.get_logger().info(f"table runs/q_{self.p['table']}.npy, epsilon {self.p['epsilon']}, "
                               f"{self.p['rate']} decisions per second; waiting for /{robot}/scan")

    def on_scan(self, msg: LaserScan) -> None:
        self.scan = arrays(msg.angle_min, msg.angle_increment, msg.ranges, msg.range_max)

    def decide(self) -> None:
        if self.scan is None:
            return
        s = robot_mdp.state(*self.scan)
        a = gridworld.epsilon_greedy(self.q[s], float(self.p["epsilon"]), self.rng)
        name, vx, omega = robot_mdp.ACTIONS[a]
        twist = Twist()
        twist.linear.x, twist.angular.z = float(vx), float(omega)
        self.cmd.publish(twist)
        now = self.get_clock().now().nanoseconds * 1e-9
        self.info.publish(String(data=json.dumps({"run": self.run, "t": now, "state": s, "action": name})))
        if now - self.said >= 1.0 or (s, a) != self.last and now - self.said >= 0.4:
            self.get_logger().info(f"state {s:2d} ({robot_mdp.describe(s)}) -> {name:10s} Q {self.q[s, a]:6.2f}")
            self.said = now
        self.last = (s, a)


def main() -> None:
    rclpy.init()
    probe = rclpy.create_node("drive_probe")
    table = probe.declare_parameter("table", PARAMETERS["table"]).value
    probe.destroy_node()
    path = paths.lab_file("runs", f"q_{table}.npy")
    if not os.path.isfile(path):
        print(f"No Q table {path}.\nTrain it first (task 2):  python3 student/train.py"
              + ("" if table == "course" else f" --name {table}"), file=sys.stderr)
        rclpy.try_shutdown()
        sys.exit(1)
    node = DriveNode(np.load(path))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.cmd.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

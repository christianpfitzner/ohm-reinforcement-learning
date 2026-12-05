#!/usr/bin/env python3
"""The monitor of the lab (given): how does the robot drive? From the truth, the scan and the simulator.

    ros2 run ohm_reinforcement_learning monitor_node.py      (the launch file starts it)

A run starts with the first message of a start of drive_node.py on /<robot>/rl/info. Every `period` s one line,
from the start of the run:

    driven     length of the true path, m
    nearest    the shortest range of any scan, m (the robot is about 0.36 m long and 0.32 m wide)
    contacts   touches of a wall or a pillar, from /sim/robots
    actions    how often the robot chose to drive ahead, an arc, a turn on the spot, in percent
    goals      task 4: the goals reached, and the distance to the next one
"""
import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


class MonitorNode(Node):

    def __init__(self):
        super().__init__("monitor", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.robot = self.declare_parameter("robot", "muster").value
        self.period = float(self.declare_parameter("period", 5.0).value)
        self.pose, self.contacts, self.info, self.heard, self.run = None, 0, None, -1e9, None
        self.create_subscription(PoseStamped, f"/{self.robot}/truth", self.on_truth, 50)
        self.create_subscription(LaserScan, f"/{self.robot}/scan", self.on_scan, 10)
        self.create_subscription(String, "/sim/robots", self.on_robots, 10)
        self.create_subscription(String, f"/{self.robot}/rl/info", self.on_info, 10)
        self.create_timer(self.period, self.report)
        self.get_logger().info(f"watching /{self.robot}/truth, /{self.robot}/scan and /sim/robots; start the "
                               "robot: ros2 run ohm_reinforcement_learning drive_node.py")

    def on_truth(self, msg: PoseStamped) -> None:
        x, y = msg.pose.position.x, msg.pose.position.y
        if self.run is not None and self.pose is not None:
            self.run["driven"] += math.hypot(x - self.pose[0], y - self.pose[1])
        self.pose = (x, y)

    def on_scan(self, msg: LaserScan) -> None:
        if self.run is not None and msg.ranges:
            self.run["nearest"] = min(self.run["nearest"], min(msg.ranges))

    def on_robots(self, msg: String) -> None:
        for robot in json.loads(msg.data):
            if robot.get("name") == self.robot:
                self.contacts = int(robot.get("contacts", 0))

    def on_info(self, msg: String) -> None:
        info = json.loads(msg.data)
        if self.run is None or info.get("run") != self.run["id"] or info["t"] < self.run["t0"]:
            self.run = {"id": info.get("run"), "t0": info["t"], "driven": 0.0, "nearest": math.inf,
                        "contacts": self.contacts, "actions": {"ahead": 0, "arc": 0, "turn": 0}}
            self.get_logger().info("new run")
        kind = info["action"].split()[0]
        self.run["actions"][kind] = self.run["actions"].get(kind, 0) + 1
        self.heard, self.info = time.monotonic(), info

    def report(self) -> None:
        if self.run is None or self.info is None or time.monotonic() - self.heard > 2.0:
            return
        counts = self.run["actions"]
        total = max(sum(counts.values()), 1)
        share = " ".join(f"{name} {100 * n / total:.0f}" for name, n in counts.items())
        self.get_logger().info(
            f"t {self.info['t'] - self.run['t0']:5.1f} s | driven {self.run['driven']:5.2f} m | nearest "
            f"{self.run['nearest']:4.2f} m | contacts {self.contacts - self.run['contacts']} | {share} %"
            + (f" | goals {self.info['reached']}, next {math.hypot(self.info['goal'][0] - self.pose[0], self.info['goal'][1] - self.pose[1]):.1f} m"
               if self.info.get("goal") and self.pose else ""))


def main() -> None:
    rclpy.init()
    node = MonitorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

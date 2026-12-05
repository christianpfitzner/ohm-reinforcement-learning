"""Lab "Reinforcement learning": the simulator in the course (or in the hall rooms) and the monitor.

    ros2 launch ohm_reinforcement_learning rl.launch.py                   # the course, where the robot learned
    ros2 launch ohm_reinforcement_learning rl.launch.py world:=rooms      # the hall of lab 5, never seen
    ros2 run ohm_reinforcement_learning drive_node.py                     # second terminal
    ros2 launch launch/rl.launch.py                                       # from the checkout

`--show-args` lists the arguments; ohm_reinforcement_learning/launching.py does the work.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))   # checkout, even via a symlink
if HERE not in sys.path:
    sys.path.append(HERE)
from ohm_reinforcement_learning.launching import describe      # noqa: E402


def generate_launch_description():
    return describe()

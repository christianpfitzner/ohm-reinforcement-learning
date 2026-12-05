"""What `launch/rl.launch.py` starts: the simulator in the course (or the hall `rooms`) and the monitor.

The simulator's own `lab.launch.py` (repository `ir-mecanum-lab`) is included with config/course.json and
worlds/course.txt of this lab (world:=rooms: config/rooms.json, the simulator's hall of lab 5) and without RViz:
the window shows the robot and its scan. The monitor (nodes/monitor_node.py) says how the robot drives. The
students' node is not started here; they run it themselves in a second terminal.
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo, \
    OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from . import paths
from .env import WORLDS

ARGS = [
    ("robot", "muster", "robot name"),
    ("world", "course", "course: the hall the robot learns in | rooms: the hall of lab 5, never seen in training"),
    ("headless", "false", "without the window (SDL dummy driver)"),
    ("seconds", "", "end after N s of simulation time (empty = until Ctrl-C)"),
]
NODE = "ros2 run ohm_reinforcement_learning drive_node.py"



def node_path(name: str) -> str:
    """One of nodes/*.py: from the checkout, or from lib/ of the install (colcon build without --symlink-install)."""
    path = paths.lab_file("nodes", name)
    if not os.path.isfile(path):
        from ament_index_python.packages import get_package_prefix
        path = os.path.join(get_package_prefix(paths.PACKAGE), "lib", paths.PACKAGE, name)
    return path


def _after_exit(event, _context):
    """The simulator ended (window closed, `seconds:=` reached): the monitor ends with it."""
    if event.action.name.startswith("mecanum_sim"):
        return [Shutdown(reason="the simulator ended")]
    return None


def _start(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)   # noqa: E731
    simulator = paths.simulator_root()
    robot, world = arg("robot"), arg("world")
    if world not in WORLDS:
        raise ValueError(f"world:={world}: course or rooms")
    config, grid = WORLDS[world]
    forwarded = {"config": paths.lab_file("config", config), "robot": robot, "rviz": "false", "truth": "true",
                 "headless": arg("headless")}
    if grid:
        forwarded["world"] = paths.lab_file("worlds", grid)
    if arg("seconds"):
        forwarded["seconds"] = arg("seconds")
    return [LogInfo(msg=f"[rl] robot '{robot}' in the hall '{world}' (simulator {simulator}); start your robot in "
                        f"a second terminal: {NODE}"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(simulator, "launch", "lab.launch.py")),
                launch_arguments=forwarded.items()),
            ExecuteProcess(cmd=[sys.executable, node_path("monitor_node.py"), "--ros-args", "-p", f"robot:={robot}"],
                           name="monitor_node", output="screen", emulate_tty=True),
            RegisterEventHandler(OnProcessExit(on_exit=_after_exit))]


def describe() -> LaunchDescription:
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default, description=text)
                              for name, default, text in ARGS]
                             + [OpaqueFunction(function=_start)])

"""The lab as a ROS 2 package: `colcon build --symlink-install`, then `ros2 launch ohm_reinforcement_learning …`.

`student/`, `nodes/` and check.py are installed into lib/: `ros2 run ohm_reinforcement_learning drive_node.py`, the
given monitor next to it, `ros2 run ohm_reinforcement_learning check.py 2.1` the tests of a block. With
--symlink-install they are symlinks to the files a group edits.
"""
from glob import glob
import os

from setuptools import setup

PACKAGE = "ohm_reinforcement_learning"

setup(
    name=PACKAGE,
    version="0.1.0",
    description="Lab 'Reinforcement learning' for the mecanum-lab simulator",
    author="Praktikum Intelligente Robotik",
    license="MIT",
    python_requires=">=3.10",
    packages=[PACKAGE],
    package_data={PACKAGE: ["hints.dat"]},
    data_files=[
        (os.path.join("share", "ament_index", "resource_index", "packages"), ["resource/" + PACKAGE]),
        (os.path.join("share", PACKAGE), ["package.xml"]),
        (os.path.join("share", PACKAGE, "launch"), glob("launch/*.py")),
        (os.path.join("share", PACKAGE, "config"), glob("config/*.json")),
        (os.path.join("share", PACKAGE, "worlds"), glob("worlds/*.txt")),
        (os.path.join("lib", PACKAGE), glob("student/*.py") + glob("nodes/*.py") + ["check.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
)

"""Tests of the lab repository: the halls fit the simulator next door, the given tools work.

    python3 -m pytest test -q          (the launch test needs ROS 2 sourced; the training needs the solution)
"""
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "student"), ROOT]
from ohm_reinforcement_learning import paths                  # noqa: E402
from ohm_reinforcement_learning.env import CLEAR, Hall        # noqa: E402
from ohm_reinforcement_learning.scan import arrays            # noqa: E402


def config(name):
    with open(paths.lab_file("config", name), encoding="utf-8") as handle:
        return json.load(handle)


def solution_or_skip():
    for name in ("gridworld.py", "robot_mdp.py", "train.py"):
        with open(os.path.join(ROOT, "student", name), encoding="utf-8") as handle:
            if re.search(r'^\s*raise NotImplementedError\("STUDENT', handle.read(), re.M):
                pytest.skip("the training needs every STUDENT block, some are not written yet")


@pytest.mark.parametrize("world, size", [("course", (12.0, 9.0)), ("rooms", (22.0, 16.0))])
def test_both_halls_load_with_their_start(world, size):
    hall = Hall(world)
    assert hall.world.size == pytest.approx(size)
    x, y, theta = config(f"{world}.json")["spawns"][0]
    assert hall.clearance(x, y) >= CLEAR, "the start of the launch file is free"
    assert config(f"{world}.json")["debug_truth"] is True, "the monitor needs /<robot>/truth"


def test_the_pillars_of_the_course_stand_free():
    hall = Hall("course")
    assert len(hall.world.circles) == 5
    for c in hall.world.circles:
        walls = min(math.hypot(max(w.x0 - c.x, 0, c.x - w.x1), max(w.y0 - c.y, 0, c.y - w.y1))
                    for w in hall.world.walls)
        assert walls - c.r >= 0.6, f"the robot fits between pillar ({c.x}, {c.y}) and the walls"


def test_a_random_start_is_free_and_still():
    hall = Hall("course", seed=3)
    rng = np.random.default_rng(3)
    for _ in range(20):
        angles, ranges = hall.reset(rng)
        x, y, _ = hall.pose()
        assert hall.clearance(x, y) >= CLEAR and np.min(ranges) > CLEAR - 0.05
        assert len(angles) == len(ranges) == 36 and np.all(np.abs(angles) <= math.pi)


def test_driving_into_a_wall_is_a_crash():
    hall = Hall("course")
    hall.reset(pose=(1.5, 4.5, math.pi))                       # 1 m from the left wall, facing it
    crashed = next((k for k in range(20) if hall.step(0.4, 0.0)[2]), None) is not None
    assert crashed and hall.steps <= 13, "0.4 m/s towards a wall 1 m away: a contact within 2.6 s"
    hall.reset(pose=(6.0, 3.0, 0.0))
    assert hall.robot.chassis.contacts == 0, "reset clears the contact"


def test_a_scan_without_echo_is_range_max():
    angles, ranges = arrays(0.0, math.pi / 2, [1.0, float("inf"), float("nan"), 9.0], 4.0)
    assert ranges == pytest.approx([1.0, 4.0, 4.0, 4.0])
    assert angles == pytest.approx([0.0, math.pi / 2, math.pi, -math.pi / 2])


def test_the_gridworld_prints_the_three_stages(capsys):
    solution_or_skip()
    import gridworld
    assert gridworld.main() == 0
    out = capsys.readouterr().out
    assert out.count("after ") == 3 and "8.90" in out and "greedy path from S: 7 steps, ends in G" in out


def test_the_solution_learns_to_drive_without_crashes(tmp_path, monkeypatch):
    solution_or_skip()
    import train
    original = paths.lab_file
    monkeypatch.setattr(paths, "lab_file", lambda *parts: str(tmp_path.joinpath(*parts))
                        if parts[:1] == ("runs",) else original(*parts))
    assert train.main(["--name", "check"]) == 0                    # 600 episodes, as in task 2
    q = np.load(tmp_path / "runs" / "q_check.npy")
    assert q.shape == (27, 5) and np.count_nonzero(q) > 80
    hall = Hall("course", seed=11)
    crashes, driven = train.test(hall, q, np.random.default_rng(11), runs=10)
    assert crashes <= 3 and driven > 8.0, f"{crashes} of 10 drives crashed, {driven:.1f} m per drive"
    assert (tmp_path / "runs" / "learning_check.png").exists()


def test_the_round_of_the_node_is_free_and_far_enough():
    hall = Hall("course")
    with open(os.path.join(ROOT, "student", "drive_node.py"), encoding="utf-8") as handle:
        text = handle.read()
    values = [float(v) for v in re.search(r'"goals": \[([^\]]*)\]', text).group(1).split(",")]
    goals = list(zip(values[0::2], values[1::2]))
    assert len(goals) == 5
    for a, b in zip(goals, goals[1:] + goals[:1]):
        assert hall.clearance(*a) >= CLEAR - 1e-9 and math.dist(a, b) >= 2.0, (a, b)
    tools = os.path.join(ROOT, "tools", "make_figures.py")
    if os.path.exists(tools):
        with open(tools, encoding="utf-8") as handle:
            assert f"DRIVE_GOALS = {values}" in handle.read(), "the figure drives the round of the node"


def test_the_goal_training_runs(tmp_path, monkeypatch):
    solution_or_skip()
    import train
    original = paths.lab_file
    monkeypatch.setattr(paths, "lab_file", lambda *parts: str(tmp_path.joinpath(*parts))
                        if parts[:1] == ("runs",) else original(*parts))
    assert train.main(["--task", "goal", "--episodes", "60", "--name", "g"]) == 0
    q = np.load(tmp_path / "runs" / "q_g.npy")
    assert q.shape == (135, 5) and np.count_nonzero(q) > 30


def test_launch_file_has_its_arguments():
    if not shutil.which("ros2"):
        pytest.skip("ROS 2 is not sourced")
    out = subprocess.run(["ros2", "launch", os.path.join(ROOT, "launch", "rl.launch.py"), "--show-args"],
                         capture_output=True, text=True, timeout=60).stdout
    for name in ("robot", "world", "headless", "seconds"):
        assert f"'{name}'" in out


def test_the_nodes_are_executable():
    for rel in ("student/drive_node.py", "student/train.py", "student/gridworld.py", "nodes/monitor_node.py"):
        path = os.path.join(ROOT, rel)
        assert os.access(path, os.X_OK), rel
        with open(path, encoding="utf-8") as handle:
            assert handle.readline().startswith("#!/usr/bin/env python3"), rel


def test_check_finds_the_lab_and_lists_every_block(capsys):
    spec = importlib.util.spec_from_file_location("check", os.path.join(ROOT, "check.py"))
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    assert check.find_root() == ROOT
    assert check.main([]) == 0
    out = capsys.readouterr().out
    for block in ("0.1", "0.2", "task 0", "1.1", "1.2", "1.3", "2.1", "4.1", "4.2", "Z.1"):
        assert f"\n{block} " in out, block

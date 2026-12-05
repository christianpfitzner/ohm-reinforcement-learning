"""Self check of the student files, one task at a time, without ROS and without the simulator.

    python3 check.py 0.2     one block (the tests of block x.y are called test_taskx_y_...)
    python3 check.py 1       a task;  python3 check.py Z.1  the extra task
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "student"), ROOT]

import gridworld                                              # noqa: E402
import robot_mdp                                              # noqa: E402
import train                                                  # noqa: E402

BEAMS = np.arctan2(np.sin(np.radians(np.arange(360))), np.cos(np.radians(np.arange(360))))   # 0 = ahead, left > 0


def scan(left=4.0, front=4.0, right=4.0, far=4.0):
    """A scan of 360 beams: the nearest echo `left`, `front`, `right` in the three sectors, `far` elsewhere."""
    ranges = np.full(360, far)
    deg = np.degrees(BEAMS)
    ranges[(deg >= 50) & (deg <= 60)] = left
    ranges[(deg >= -5) & (deg <= 5)] = front
    ranges[(deg >= -60) & (deg <= -50)] = right
    return BEAMS, ranges


# ------------------------------------------------------------------ task 0

def test_task0_1_epsilon_zero_takes_the_best_action():
    rng = np.random.default_rng(1)
    picks = {gridworld.epsilon_greedy(np.array([0.1, 2.0, -1.0, 0.5]), 0.0, rng) for _ in range(50)}
    assert picks == {1}, "epsilon 0: always the action with the largest Q"


def test_task0_1_epsilon_one_tries_every_action_alike():
    rng = np.random.default_rng(2)
    counts = np.bincount([gridworld.epsilon_greedy(np.array([0.0, 5.0, 0.0, 0.0]), 1.0, rng)
                          for _ in range(4000)], minlength=4)
    assert counts.sum() == 4000 and np.all(counts > 850), f"epsilon 1: each of 4 actions about 1000 times, {counts}"


def test_task0_1_epsilon_02_explores_one_time_in_five():
    rng = np.random.default_rng(3)
    best = sum(gridworld.epsilon_greedy(np.array([0.0, 0.0, 3.0, 0.0]), 0.2, rng) == 2 for _ in range(10000))
    assert best / 10000 == pytest.approx(0.8 + 0.2 / 4, abs=0.02), "0.8 exploit, and a random pick is the best one too"


def test_task0_1_returns_a_plain_number():
    a = gridworld.epsilon_greedy(np.array([1.0, 2.0]), 0.0, np.random.default_rng(0))
    assert isinstance(a, int)


def test_task0_2_the_update_of_the_script():
    q = np.zeros((2, 4))
    q[0, 3] = 4.0                                            # Q(s, right) = 4.0
    q[1] = [1.0, 8.0, 2.0, 0.0]                              # the best action of s' is worth 8.0
    error = gridworld.td_update(q, 0, 3, -0.1, 1, False, 0.5, 0.9)
    assert error == pytest.approx(3.1), "TD target -0.1 + 0.9 * 8.0 = 7.1, error 7.1 - 4.0"
    assert q[0, 3] == pytest.approx(5.55), "4.0 + 0.5 * 3.1, as in the script"
    assert q[1] == pytest.approx([1.0, 8.0, 2.0, 0.0]) and np.count_nonzero(q[0]) == 1, "only Q[s, a] changes"


def test_task0_2_at_the_end_of_an_episode_there_is_no_look_ahead():
    q = np.zeros((2, 2))
    q[1] = [100.0, 100.0]
    gridworld.td_update(q, 0, 1, 10.0, 1, True, 0.5, 0.9)
    assert q[0, 1] == pytest.approx(5.0), "done: the target is r = 10 alone, Q moves half the way"


def test_task0_all_values_as_in_the_corridor_of_the_script():
    q = gridworld.train(1000)
    v = lambda col, row: np.max(q[gridworld.number((col, row))])           # noqa: E731
    assert v(4, 3) == pytest.approx(10.0, abs=0.01)
    assert [v(3, 3), v(2, 3), v(1, 3)] == pytest.approx([8.9, 7.91, 7.019], abs=0.01), \
        "1, 2, 3 steps from the goal: V(n) of the corridor example"
    path = gridworld.greedy_path(q)
    assert path[-1] == gridworld.GOAL and len(path) - 1 == 7, "the greedy policy: S to G in 7 moves"


# ------------------------------------------------------------------ task 1

def test_task1_1_the_nearest_echo_of_each_sector():
    assert robot_mdp.sector_distances(*scan(left=0.3, front=1.2, right=0.7)) == pytest.approx((0.3, 1.2, 0.7))


def test_task1_1_beams_behind_and_between_do_not_count():
    angles, ranges = scan()
    ranges[np.abs(np.degrees(BEAMS)) > 100] = 0.1            # a wall right behind the robot
    ranges[np.abs(np.degrees(BEAMS) - 90) < 5] = 0.1          # and one exactly on the left, at 85 to 95 deg
    assert robot_mdp.sector_distances(angles, ranges) == pytest.approx((4.0, 4.0, 4.0)), \
        "left is 20 to 80 deg, front -20 to 20, right -80 to -20"


def test_task1_1_the_sector_borders_belong_to_it():
    angles = np.radians([20.0, -20.0, 80.0, -80.0, 50.0, 0.0, -50.0])
    ranges = np.array([0.5, 0.6, 0.7, 0.8, 3.0, 3.0, 3.0])
    assert robot_mdp.sector_distances(angles, ranges) == pytest.approx((0.5, 0.5, 0.6)), \
        "lo <= angle <= hi: 20 deg is left and front, -20 deg front and right"


def test_task1_2_all_near_is_0_and_all_far_is_26():
    assert robot_mdp.state(*scan(0.2, 0.2, 0.2, far=0.2)) == 0
    assert robot_mdp.state(*scan()) == 26


@pytest.mark.parametrize("left, front, right, s", [
    (0.3, 4.0, 0.5, 7),           # near, far, mid: 0 * 9 + 2 * 3 + 1
    (0.5, 0.3, 4.0, 11),          # mid, near, far: 9 + 0 + 2
    (4.0, 0.5, 0.3, 21),          # far, mid, near: 18 + 3 + 0
])
def test_task1_2_three_digits_to_the_base_3(left, front, right, s):
    assert robot_mdp.state(*scan(left, front, right)) == s, robot_mdp.describe(s)


def test_task1_2_the_borders_of_the_bins():
    assert robot_mdp.state(*scan(0.349, 0.35, 0.7)) == 0 * 9 + 1 * 3 + 2, "0.35 is already mid, 0.7 far"


def test_task1_3_a_crash_costs_whatever_the_action():
    assert [robot_mdp.reward(a, True) for a in range(5)] == [robot_mdp.CRASH] * 5


def test_task1_3_ahead_pays_more_than_an_arc_more_than_a_turn():
    assert [robot_mdp.reward(a, False) for a in range(5)] == [
        robot_mdp.AHEAD, robot_mdp.ARC, robot_mdp.ARC, robot_mdp.TURN, robot_mdp.TURN]


# ------------------------------------------------------------------ task 2

class Corridor:
    """A made-up hall: the scan says "front near" until the robot turns, ahead three times is a crash."""

    def __init__(self):
        self.actions, self.ahead = [], 0

    def reset(self, rng):
        self.ahead = 0
        return scan(4.0, 0.3, 4.0)

    def step(self, vx, omega):
        self.actions.append((vx, omega))
        if omega:
            return (*scan(), False)                           # turned away: all far
        self.ahead += 1
        return (*scan(4.0, 0.3, 4.0), self.ahead >= 3)


def rewards(a, crashed):
    """The reward of task 1, written out here: the tests of 2.1 do not need your 1.3."""
    return -10.0 if crashed else (0.2 if a == 0 else -0.1)


def test_task2_1_one_episode_drives_learns_and_stops_at_the_crash():
    hall, q = Corridor(), np.zeros((27, 5))
    total, steps, crashed = train.run_episode(hall, q, 0.0, 0.5, 0.9, np.random.default_rng(0), rewards, steps=10)
    assert hall.actions == [(0.4, 0.0)] * 3, "epsilon 0 and an empty table: action 0, ahead, until the crash"
    assert (steps, crashed) == (3, True) and total == pytest.approx(0.2 + 0.2 - 10.0)
    assert q[20, 0] == pytest.approx(-4.9025), \
        "state 20 (left far, front near, right far), ahead three times: Q 0.1, then 0.195, then the crash"
    assert np.count_nonzero(q) == 1, "only Q[20, ahead] was ever updated"


def test_task2_1_a_turn_away_is_learned_as_better():
    hall, q = Corridor(), np.zeros((27, 5))
    q[20, 3] = 0.5                                            # turn left is known to be good in "front near"
    total, steps, crashed = train.run_episode(hall, q, 0.0, 0.5, 0.9, np.random.default_rng(0), rewards, steps=1)
    assert hall.actions == [(0.0, 1.5)], "the action with the largest Q: turn left"
    assert (steps, crashed, total) == (1, False, pytest.approx(-0.1)), "one step, no crash, the reward of a turn"
    assert q[20, 3] == pytest.approx(0.5 + 0.5 * (-0.1 + 0.9 * 0.0 - 0.5)), "TD update of the turn, s' = all far"


def test_task2_1_uses_the_reward_it_is_given():
    hall, q = Corridor(), np.zeros((27, 5))
    total, _, _ = train.run_episode(hall, q, 0.0, 0.5, 0.9, np.random.default_rng(0),
                                    reward_fn=lambda a, crashed: 1.0, steps=10)
    assert total == pytest.approx(3.0), "reward_fn, not robot_mdp.reward"


# ------------------------------------------------------------------ task 4

@pytest.mark.parametrize("goal, g", [
    ((3.0, 2.0), 0),             # straight ahead
    ((3.0, 2.3), 0),             # 17 deg to the left: still ahead
    ((2.0, 4.0), 1),             # 90 deg to the left
    ((3.0, 1.0), 2),             # 45 deg to the right
    ((0.0, 2.5), 3),             # behind, a little to the left
    ((0.0, 1.5), 4),             # behind, a little to the right
])
def test_task4_1_where_the_goal_lies(goal, g):
    assert robot_mdp.goal_sector((2.0, 2.0, 0.0), goal) == g, robot_mdp.GOAL_SECTORS[g]


def test_task4_1_relative_to_the_heading():
    pose = (0.0, 0.0, math.radians(170.0))                   # facing almost -x
    assert robot_mdp.goal_sector(pose, (-5.0, 0.0)) == 0, "10 deg off the heading: ahead"
    assert robot_mdp.goal_sector(pose, (-5.0, -5.0)) == 1, "225 deg in the hall is 55 deg to the left: wrap"
    assert robot_mdp.goal_sector(pose, (5.0, 0.5)) == 4, "almost behind, on the right side of the robot"


def test_task4_1_the_borders():
    assert robot_mdp.goal_sector((0.0, 0.0, 0.0), (math.cos(math.radians(19.9)), math.sin(math.radians(19.9)))) == 0
    assert robot_mdp.goal_sector((0.0, 0.0, 0.0), (math.cos(math.radians(89.9)), math.sin(math.radians(89.9)))) == 1
    assert robot_mdp.goal_sector((0.0, 0.0, 0.0), (math.cos(math.radians(-90.1)), math.sin(math.radians(-90.1)))) == 4


def test_task4_2_crash_and_goal_end_the_episode_with_their_reward():
    assert robot_mdp.goal_reward(True, False, 2.0, 1.9) == robot_mdp.CRASH
    assert robot_mdp.goal_reward(False, True, 0.45, 0.38) == robot_mdp.GOAL
    assert robot_mdp.goal_reward(True, True, 0.45, 0.38) == robot_mdp.CRASH, "a crash at the goal is a crash"


def test_task4_2_the_gain_in_potential_pays():
    assert robot_mdp.goal_reward(False, False, -4.0, -3.8) == pytest.approx(0.2 + robot_mdp.STEP), "after - before"
    assert robot_mdp.goal_reward(False, False, -4.0, -4.3) == pytest.approx(-0.3 + robot_mdp.STEP)
    assert robot_mdp.goal_reward(False, False, -4.0, -4.0) == pytest.approx(robot_mdp.STEP), "standing costs a step"


def test_task4_2_closer_and_turned_towards_the_goal_pays():
    goal = (5.0, 0.0)
    start = robot_mdp.potential((0.0, 0.0, math.pi / 2), goal)            # 5 m away, goal on the right
    turned = robot_mdp.potential((0.0, 0.0, 0.0), goal)                   # turned towards it
    closer = robot_mdp.potential((1.0, 0.0, 0.0), goal)                   # and 1 m closer
    assert robot_mdp.goal_reward(False, False, start, turned) == pytest.approx(robot_mdp.HEADING + robot_mdp.STEP)
    assert robot_mdp.goal_reward(False, False, turned, closer) == pytest.approx(robot_mdp.PROGRESS + robot_mdp.STEP)


# ------------------------------------------------------------------ extra task

def test_extra_Z1_alive_pays_the_same_for_every_action():
    assert [robot_mdp.reward_alive(a, False) for a in range(5)] == [robot_mdp.ALIVE] * 5
    assert [robot_mdp.reward_alive(a, True) for a in range(5)] == [robot_mdp.CRASH] * 5
    assert not math.isclose(robot_mdp.ALIVE, 0.0)

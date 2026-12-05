"""Task 1: the robot as a Markov decision process: what it sees (the state), what it can do (the actions) and
what it is told (the reward).

    angles   numpy array, the angle of every beam in the frame of the robot, in (-pi, pi], 0 = ahead, left positive
    ranges   numpy array, the range of every beam in m; a beam without an echo has the largest range

The state is three numbers of the scan, each one coarse: how close is the nearest echo on the left, ahead and on
the right, as near / mid / far. Three digits with three values each: 27 states. The robot does not know where it
is in the hall. It only knows what is around it, and that is why a table it learned in one hall also drives in
another one.

You write sector_distances (STUDENT 1.1), state (STUDENT 1.2) and reward (STUDENT 1.3).

Task 4 adds a goal: where it lies seen from the robot is one more digit of the state, five values (goal_sector,
STUDENT 4.1), so 27 * 5 = 135 states; and the reward pays for getting closer to the goal and for turning towards it (goal_reward, STUDENT 4.2).
"""
import math

import numpy as np

SECTORS = (("left", 20.0, 80.0), ("front", -20.0, 20.0), ("right", -80.0, -20.0))   # degrees, from, to
BINS = (0.35, 0.7)              # m: nearer than 0.35 is near (0), nearer than 0.7 mid (1), else far (2)
LEVELS = ("near", "mid", "far")
N_STATES = 27

# name, vx in m/s, omega in rad/s: what the robot can do in one step of 0.2 s
ACTIONS = (("ahead", 0.4, 0.0),
           ("arc left", 0.25, 0.8),
           ("arc right", 0.25, -0.8),
           ("turn left", 0.0, 1.5),
           ("turn right", 0.0, -1.5))

CRASH = -10.0                   # touching a wall or a pillar; the episode ends
AHEAD, ARC, TURN = 0.3, 0.0, -0.1       # the reward of one step without a crash, by the kind of action
ALIVE = 0.1                     # extra task: the reward of every step without a crash

# task 4: where the goal lies, seen from the robot, degrees from the heading (0 = ahead, left positive)
GOAL_SECTORS = ("ahead", "left", "right", "behind left", "behind right")
AHEAD_DEG, SIDE_DEG = 20.0, 90.0     # ahead: |beta| <= 20; left: 20 < beta <= 90; right: -90 <= beta < -20
N_GOAL_STATES = N_STATES * len(GOAL_SECTORS)
GOAL = 10.0                     # the goal is reached; the episode ends
PROGRESS = 2.0                  # potential per m closer to the goal
HEADING = 1.0                   # potential for facing the goal: HEADING * cos(beta)
STEP = -0.05                    # every step costs a little: the robot is to hurry


def sector_distances(angles, ranges):
    """The nearest echo in each sector of SECTORS: (left, front, right) in m."""
    distances = []
    # for every sector (name, lo, hi) of SECTORS: the beams with lo <= angle <= hi (the angles in degrees:
    # np.radians), and the smallest range among them (np.min); append it to distances
    # TODO STUDENT 1.1
    raise NotImplementedError("STUDENT 1.1")
    return tuple(distances)


def state(angles, ranges):
    """The number of the state, 0 to 26.

    Each of the three distances becomes a digit, 0 near, 1 mid, 2 far, and the three digits are read as one
    number to the base 3: left * 9 + front * 3 + right. All near is 0, all far is 26.
    """
    left, front, right = sector_distances(angles, ranges)
    # the digit of each distance with BINS: below BINS[0] 0, below BINS[1] 1, else 2 (np.digitize(d, BINS)
    # does it; int(...) makes it a plain number); then s = left digit * 9 + front digit * 3 + right digit
    # TODO STUDENT 1.2
    raise NotImplementedError("STUDENT 1.2")
    return s


def reward(action, crashed):
    """What the robot is told after one action: CRASH for a crash; otherwise AHEAD, ARC or TURN by the kind
    of action (the name in ACTIONS starts with "ahead", "arc" or "turn")."""
    name = ACTIONS[action][0]
    # CRASH if crashed; else AHEAD for "ahead", ARC for an arc, TURN for a turn on the spot
    # TODO STUDENT 1.3
    raise NotImplementedError("STUDENT 1.3")
    return r


def reward_alive(action, crashed):
    """Extra task: a reward that only asks to stay alive. CRASH for a crash, ALIVE for every other step."""
    # CRASH if crashed, else ALIVE, whatever the action was
    # TODO STUDENT Z.1
    raise NotImplementedError("STUDENT Z.1")
    return r


def goal_sector(pose, goal):
    """Task 4: where the goal lies, seen from the robot: 0 ahead, 1 left, 2 right, 3 behind left, 4 behind right.

    pose  (x, y, theta) of the robot in the hall; goal (x, y)
    """
    x, y, theta = pose
    # beta: the direction to the goal (math.atan2) minus the heading theta, wrapped into (-pi, pi] (wrap) and in
    # degrees (math.degrees); then the sector: |beta| <= AHEAD_DEG ahead, up to SIDE_DEG left (beta > 0) or
    # right, beyond that behind left (beta > 0) or behind right
    # TODO STUDENT 4.1
    raise NotImplementedError("STUDENT 4.1")
    return g


def goal_state(angles, ranges, pose, goal):
    """Task 4: the state with the goal, 0 to 134: the state of the scan times 5 plus the goal sector."""
    return state(angles, ranges) * len(GOAL_SECTORS) + goal_sector(pose, goal)


def potential(pose, goal):
    """Task 4: how good the pose is for reaching the goal: -PROGRESS * distance + HEADING * cos(beta). It grows when
    the robot gets closer and when it turns towards the goal (beta: the angle to the goal, 0 = straight ahead)."""
    x, y, theta = pose
    beta = math.atan2(goal[1] - y, goal[0] - x) - theta
    return -PROGRESS * math.hypot(goal[0] - x, goal[1] - y) + HEADING * math.cos(beta)


def goal_reward(crashed, reached, before, after):
    """Task 4: CRASH for a crash, GOAL when the goal is reached, otherwise what the step gained in potential
    (after - before: the potential of the pose after and before the step) plus the STEP cost."""
    # CRASH if crashed, else GOAL if reached, else the gain in potential after - before, plus STEP
    # TODO STUDENT 4.2
    raise NotImplementedError("STUDENT 4.2")
    return r


def wrap(angle):
    """The angle in (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def describe(s):
    """A state number in words, e.g. 14 -> 'left mid, front mid, right far'; a goal state (27 and more) also says
    where the goal lies."""
    if s >= N_STATES:
        return f"{describe(s // len(GOAL_SECTORS))}, goal {GOAL_SECTORS[s % len(GOAL_SECTORS)]}"
    digits = (s // 9, s // 3 % 3, s % 3)
    return ", ".join(f"{name} {LEVELS[d]}" for (name, _, _), d in zip(SECTORS, digits))

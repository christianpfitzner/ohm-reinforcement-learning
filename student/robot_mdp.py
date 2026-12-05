"""Task 1: the robot as a Markov decision process: what it sees (the state), what it can do (the actions) and
what it is told (the reward).

    angles   numpy array, the angle of every beam in the frame of the robot, in (-pi, pi], 0 = ahead, left positive
    ranges   numpy array, the range of every beam in m; a beam without an echo has the largest range

The state is three numbers of the scan, each one coarse: how close is the nearest echo on the left, ahead and on
the right, as near / mid / far. Three digits with three values each: 27 states. The robot does not know where it
is in the hall. It only knows what is around it, and that is why a table it learned in one hall also drives in
another one.

You write sector_distances (STUDENT 1.1), state (STUDENT 1.2) and reward (STUDENT 1.3).
"""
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


def describe(s):
    """A state number in words, e.g. 14 -> 'left mid, front mid, right far'."""
    digits = (s // 9, s // 3 % 3, s % 3)
    return ", ".join(f"{name} {LEVELS[d]}" for (name, _, _), d in zip(SECTORS, digits))

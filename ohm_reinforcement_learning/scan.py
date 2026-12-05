"""A laser scan as two numpy arrays, the same for the training (env.py) and for ROS (drive_node.py)."""
import math

import numpy as np


def arrays(angle_min, angle_increment, ranges, range_max):
    """(angles, ranges): the angle of every beam in (-pi, pi], 0 = straight ahead, left positive, and its range
    in m. A beam without an echo (inf, nan, or range_max and more) gets range_max: nothing is closer there."""
    r = np.asarray(ranges, dtype=float)
    r = np.where(np.isfinite(r), np.minimum(r, range_max), range_max)
    a = angle_min + angle_increment * np.arange(len(r))
    a = np.arctan2(np.sin(a), np.cos(a))
    return a, r


def wrap(angle):
    """The angle in (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))

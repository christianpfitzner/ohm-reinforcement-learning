#!/usr/bin/env python3
"""Task 0: Q-learning on the grid of the script. No robot, no ROS: a table of numbers.

    python3 student/gridworld.py            train, show the values and the policy after 10, 100 and 1000 episodes

The grid of the script (cycle 7, section 7.1, the running example), 5 x 4 cells:

    row 3    .  .  .  .  G         S start, G goal, X pit, # obstacle
    row 2    .  .  #  .  X         actions: up, down, left, right; a move into the border or the obstacle
    row 1    .  .  .  .  .         leaves the robot where it is
    row 0    S  .  .  .  .
           col 0  1  2  3  4

Rewards: -0.1 for every step. In G the next action gives +10, in X -10, and the episode ends.

You write epsilon_greedy (STUDENT 0.1) and td_update (STUDENT 0.2). Task 2 uses both again for the robot.
"""
import os
import sys

import numpy as np

COLS, ROWS = 5, 4
START, GOAL, PIT, OBSTACLE = (0, 0), (4, 3), (4, 2), (2, 2)         # (col, row)
MOVES = ((0, 1), (0, -1), (-1, 0), (1, 0))                           # up, down, left, right
ARROWS = "^v<>"
STEP, WIN, LOSE = -0.1, 10.0, -10.0


def epsilon_greedy(q_row, epsilon, rng):
    """The action to take in a state: with probability epsilon a random one (explore), else the best one (exploit).

    Args:
        q_row: The Q values of the state, one per action (numpy array).
        epsilon: Probability of a random action, 0 to 1.
        rng: A numpy random generator: rng.random() is a number in [0, 1), rng.integers(n) one of 0 ... n-1.

    Returns:
        The number of the action, 0 ... len(q_row) - 1.
    """
    # explore with probability epsilon: a random action of all len(q_row); otherwise exploit: the action
    # with the largest Q value (np.argmax)
    # TODO STUDENT 0.1
    raise NotImplementedError("STUDENT 0.1")
    return int(action)


def td_update(q, s, a, r, s_next, done, alpha, gamma):
    """Q-learning, script (7.5): Q[s, a] moves a fraction alpha of the way to the TD target.

    Args:
        q: The Q table, one row per state, one column per action. Changed in place.
        s, a: The state and the action taken in it.
        r: The reward the action got.
        s_next: The state the action led to.
        done: True if the episode ended with this action: there is nothing after s_next, the target is r alone.
        alpha: Learning rate.
        gamma: Discount factor.

    Returns:
        The TD error, target - Q[s, a] before the update.
    """
    # the TD target: r + gamma * the largest Q of s_next, or r alone when done; the TD error: target - Q[s, a];
    # then move Q[s, a] by alpha * error
    # TODO STUDENT 0.2
    raise NotImplementedError("STUDENT 0.2")
    return error


# ---------------------------------------------------------------------------------------------- given

def number(cell):
    """The state number of a cell (col, row): 0 ... 19."""
    return cell[1] * COLS + cell[0]


class Grid:
    """The grid world: reset() and step(action) as for the robot in task 2."""

    def reset(self):
        self.cell = START
        return number(self.cell)

    def step(self, action):
        """(next state, reward, done) after one action."""
        if self.cell == GOAL:
            return number(self.cell), WIN, True
        if self.cell == PIT:
            return number(self.cell), LOSE, True
        dx, dy = MOVES[action]
        x, y = self.cell[0] + dx, self.cell[1] + dy
        if 0 <= x < COLS and 0 <= y < ROWS and (x, y) != OBSTACLE:
            self.cell = (x, y)
        return number(self.cell), STEP, False


def train(episodes, q=None, alpha=0.5, gamma=0.9, epsilon=0.2, seed=1, max_steps=100):
    """Q-learning on the grid; returns the Q table (a new one, or `q` trained further)."""
    rng = np.random.default_rng(seed)
    q = np.zeros((COLS * ROWS, len(MOVES))) if q is None else q
    grid = Grid()
    for _ in range(episodes):
        s = grid.reset()
        for _ in range(max_steps):
            a = epsilon_greedy(q[s], epsilon, rng)
            s_next, r, done = grid.step(a)
            td_update(q, s, a, r, s_next, done, alpha, gamma)
            s = s_next
            if done:
                break
    return q


def greedy_path(q, max_steps=30):
    """The cells the greedy policy visits from S, until G or X or max_steps."""
    grid, path = Grid(), [START]
    s = grid.reset()
    for _ in range(max_steps):
        if grid.cell in (GOAL, PIT):
            break
        s, _, _ = grid.step(int(np.argmax(q[s])))
        path.append(grid.cell)
    return path


def show(q, title):
    """The values V(s) = max Q(s, .) and the greedy action of every cell, top row first."""
    lines = [title, "", "  values V = max Q" + " " * 21 + "policy"]
    for row in reversed(range(ROWS)):
        values, arrows = [], []
        for col in range(COLS):
            cell = (col, row)
            if cell == OBSTACLE:
                values.append("    #  ")
                arrows.append("#")
                continue
            v = q[number(cell)]
            values.append(f"{np.max(v):6.2f} ")
            unknown = not np.any(v)
            arrows.append({GOAL: "G", PIT: "X"}.get(cell, "." if unknown else ARROWS[int(np.argmax(v))]))
        lines.append(f"  {''.join(values)}     {'  '.join(arrows)}")
    return "\n".join(lines)


def main():
    q = None
    for done, more in ((10, 10), (100, 90), (1000, 900)):
        q = train(more, q, seed=done)
        print(show(q, f"after {done} episodes (alpha 0.5, gamma 0.9, epsilon 0.2)") + "\n")
    path = greedy_path(q)
    print(f"greedy path from S: {len(path) - 1} steps, ends in {'G' if path[-1] == GOAL else path[-1]}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(main())

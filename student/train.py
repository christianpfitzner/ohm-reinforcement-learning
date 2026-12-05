#!/usr/bin/env python3
"""Task 2: the robot learns in the course: Q-learning with your blocks of tasks 0 and 1, in the simulator
without a window, about 200 times faster than real time.

    python3 student/train.py                              600 episodes in the course: runs/q_course.npy
    python3 student/train.py --gamma 0.5 --name gamma05   the same with another discount factor
    python3 student/train.py --reward alive --name alive  extra task: the reward of reward_alive

An episode starts at a random free pose and ends with a crash or after --steps actions (250 = 50 s).
epsilon falls from 1 (only random actions) to 0.05 over the first half of the episodes, then stays.
At the end the table drives 20 times 60 s without exploration (the test), and the run is written to runs/:

    runs/q_<name>.npy           the Q table, 27 x 5: drive_node.py drives with it in task 3
    runs/learning_<name>.png    return and crashes per episode
    runs/learning_<name>.csv    the same as numbers

You write one block: STUDENT 2.1, one step of the robot inside run_episode.
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))           # student/, also via the installed symlink
for path in (HERE, os.path.dirname(HERE)):                    # your files, then the package next door
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np                                            # noqa: E402

import gridworld                                              # noqa: E402
import robot_mdp                                              # noqa: E402
from ohm_reinforcement_learning import paths                  # noqa: E402
from ohm_reinforcement_learning.env import DT, Hall           # noqa: E402

REWARDS = {"default": robot_mdp.reward, "alive": robot_mdp.reward_alive}


def run_episode(hall, q, epsilon, alpha, gamma, rng, reward_fn=robot_mdp.reward, steps=250):
    """One episode of Q-learning: from a random start until a crash or `steps` actions.

    Returns:
        (return, actions, crashed): the sum of the rewards, the number of actions, whether it ended in a crash.
    """
    angles, ranges = hall.reset(rng)
    s = robot_mdp.state(angles, ranges)
    total, crashed, k = 0.0, False, 0
    for k in range(1, steps + 1):
        # one step: the action a with epsilon_greedy (gridworld.py) from the row q[s]; its vx and omega from
        # robot_mdp.ACTIONS[a]; hall.step(vx, omega) drives it and returns (angles, ranges, crashed); the
        # reward r with reward_fn(a, crashed); the new state s_next; td_update (done = crashed); s = s_next
        # TODO STUDENT 2.1
        raise NotImplementedError("STUDENT 2.1")
        total += r
        if crashed:
            break
    return total, k, crashed


def test(hall, q, rng, runs=20, steps=300):
    """The table without exploration: `runs` drives of `steps` actions. (crashes, mean m driven per run)."""
    crashes, driven = 0, 0.0
    for _ in range(runs):
        angles, ranges = hall.reset(rng)
        x0, y0, _ = hall.pose()
        for _ in range(steps):
            _, vx, omega = robot_mdp.ACTIONS[int(np.argmax(q[robot_mdp.state(angles, ranges)]))]
            x, y, _ = hall.pose()
            angles, ranges, crashed = hall.step(vx, omega)
            x1, y1, _ = hall.pose()
            driven += float(np.hypot(x1 - x, y1 - y))
            if crashed:
                crashes += 1
                break
    return crashes, driven / runs


def policy_table(q):
    """The best action of every state, and how sure: the state, its words, the action, its Q and the second Q."""
    rows = []
    for s in range(robot_mdp.N_STATES):
        order = np.argsort(q[s])[::-1]
        best = robot_mdp.ACTIONS[order[0]][0] if np.any(q[s]) else "(never seen)"
        rows.append(f"  {s:2d}  {robot_mdp.describe(s):32s} {best:12s} {q[s][order[0]]:6.2f} {q[s][order[1]]:6.2f}")
    return "\n".join(["state  left, front, right               best action    Q  second"] + rows)


def plot(log, path, title):
    """Return per episode (and its mean over 25), crashes per 25 episodes, as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    returns = np.array([row[1] for row in log])
    crashed = np.array([row[3] for row in log], dtype=float)
    n = np.arange(1, len(log) + 1)
    k = min(25, len(log))
    mean = np.convolve(returns, np.ones(k) / k, mode="valid")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    top.plot(n, returns, ".", ms=2, color="0.7", label="return of an episode")
    top.plot(n[k - 1:], mean, color="#C8372D", lw=2, label=f"mean of {k}")
    top.set_ylabel("return")
    top.legend(loc="lower right")
    top.set_title(title)
    blocks = len(log) // k
    bottom.bar(np.arange(blocks) * k + k / 2, [crashed[i * k:(i + 1) * k].sum() for i in range(blocks)],
               width=k * 0.8, color="#5A5A5A")
    bottom.set_ylabel(f"crashes per {k}")
    bottom.set_xlabel("episode")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Q-learning for the robot in the simulator, without window.")
    ap.add_argument("--world", default="course", help="course (default) or rooms")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--steps", type=int, default=250, help="actions per episode at most (0.2 s each)")
    ap.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    ap.add_argument("--gamma", type=float, default=0.9, help="discount factor")
    ap.add_argument("--reward", default="default", choices=sorted(REWARDS), help="reward (alive: extra task)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="", help="name of the run in runs/ (default: the world)")
    a = ap.parse_args(argv)
    name = a.name or a.world
    rng = np.random.default_rng(a.seed)
    hall = Hall(a.world, seed=a.seed)
    q = np.zeros((robot_mdp.N_STATES, len(robot_mdp.ACTIONS)))
    log, start, every = [], time.time(), max(1, a.episodes // 12)
    print(f"Q-learning in the {a.world}: {a.episodes} episodes of at most {a.steps * DT:.0f} s, alpha {a.alpha}, "
          f"gamma {a.gamma}, reward {a.reward}")
    for episode in range(1, a.episodes + 1):
        epsilon = max(0.05, 1.0 - (episode - 1) / (a.episodes / 2))
        total, steps, crashed = run_episode(hall, q, epsilon, a.alpha, a.gamma, rng, REWARDS[a.reward], a.steps)
        log.append((episode, total, steps, crashed, epsilon))
        if episode % every == 0:
            last = log[-every:]
            print(f"episode {episode:4d} | return {np.mean([r[1] for r in last]):6.1f} | "
                  f"{np.mean([r[2] for r in last]) * DT:4.0f} s | crashes {sum(r[3] for r in last):3d} of "
                  f"{len(last)} | epsilon {epsilon:4.2f} | {time.time() - start:4.0f} s", flush=True)
    crashes, driven = test(hall, q, rng)
    print(f"\ntest without exploration: {crashes} crashes in 20 drives of 60 s, {driven:.1f} m per drive\n")
    print(policy_table(q))
    folder = paths.lab_file("runs")
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, f"q_{name}.npy"), q)
    with open(os.path.join(folder, f"learning_{name}.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "return", "steps", "crashed", "epsilon"])
        writer.writerows(log)
    plot(log, os.path.join(folder, f"learning_{name}.png"),
         f"{name}: alpha {a.alpha}, gamma {a.gamma}, reward {a.reward}; test: {crashes} of 20 crash")
    print(f"\nwritten: runs/q_{name}.npy, runs/learning_{name}.png, runs/learning_{name}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

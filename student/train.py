#!/usr/bin/env python3
"""Task 2: the robot learns in the course: Q-learning with your blocks of tasks 0 and 1, in the simulator
without a window, about 200 times faster than real time.

    python3 student/train.py                              600 episodes in the course: runs/q_course.npy
    python3 student/train.py --gamma 0.5 --name gamma05   the same with another discount factor
    python3 student/train.py --reward alive --name alive  extra task: the reward of reward_alive
    python3 student/train.py --task goal                  task 4: drive to goals, runs/q_goal.npy

An episode starts at a random free pose and ends with a crash or after --steps actions (250 = 50 s).
epsilon falls from 1 (only random actions) to 0.05 over the first half of the episodes, then stays.
At the end the table drives 20 times 60 s without exploration (the test), and the run is written to runs/:

    runs/q_<name>.npy           the Q table, 27 x 5: drive_node.py drives with it in task 3
    runs/learning_<name>.png    return and crashes per episode
    runs/learning_<name>.csv    the same as numbers

You write one block: STUDENT 2.1, one step of the robot inside run_episode. Task 4 (--task goal) runs the same
loop with a goal, in run_goal_episode: 1500 episodes, each with a new random goal, the table 135 x 5, and alpha
falls from 0.2 to 0.02 over the episodes: the goals change all the time, the late episodes only fine-tune.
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
from ohm_reinforcement_learning.env import DT, REACH, Hall    # noqa: E402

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


def run_goal_episode(hall, q, epsilon, alpha, gamma, rng, steps=300):
    """Task 4: one episode with a goal, the loop of run_episode with goal_state and goal_reward. It ends with a
    crash, at the goal, or after `steps` actions. Returns (return, actions, crashed, reached)."""
    angles, ranges = hall.reset(rng)
    goal = hall.random_goal(rng)
    s, before = robot_mdp.goal_state(angles, ranges, hall.pose(), goal), robot_mdp.potential(hall.pose(), goal)
    total, crashed, reached, k = 0.0, False, False, 0
    for k in range(1, steps + 1):
        a = gridworld.epsilon_greedy(q[s], epsilon, rng)
        _, vx, omega = robot_mdp.ACTIONS[a]
        angles, ranges, crashed = hall.step(vx, omega)
        after = robot_mdp.potential(hall.pose(), goal)
        reached = hall.distance(goal) < REACH
        r = robot_mdp.goal_reward(crashed, reached, before, after)
        s_next = robot_mdp.goal_state(angles, ranges, hall.pose(), goal)
        gridworld.td_update(q, s, a, r, s_next, crashed or reached, alpha, gamma)
        s, before = s_next, after
        total += r
        if crashed or reached:
            break
    return total, k, crashed, reached


def test_goals(hall, q, rng, runs=20, steps=300):
    """Task 4 without exploration: `runs` drives to a random goal, at most `steps` actions each.
    (reached, crashes, mean s to the goal of those reached)."""
    reached, crashes, seconds = 0, 0, []
    for _ in range(runs):
        angles, ranges = hall.reset(rng)
        goal = hall.random_goal(rng)
        for k in range(1, steps + 1):
            s = robot_mdp.goal_state(angles, ranges, hall.pose(), goal)
            _, vx, omega = robot_mdp.ACTIONS[int(np.argmax(q[s]))]
            angles, ranges, crashed = hall.step(vx, omega)
            if crashed:
                crashes += 1
                break
            if hall.distance(goal) < REACH:
                reached += 1
                seconds.append(k * DT)
                break
    return reached, crashes, float(np.mean(seconds)) if seconds else float("nan")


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
    ap.add_argument("--task", default="drive", choices=("drive", "goal"), help="drive (task 2) or goal (task 4)")
    ap.add_argument("--world", default="course", help="course (default) or rooms")
    ap.add_argument("--episodes", type=int, help="default: 600 for drive, 1500 for goal")
    ap.add_argument("--steps", type=int, help="actions per episode at most (0.2 s each); default 250, goal 300")
    ap.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    ap.add_argument("--gamma", type=float, default=0.9, help="discount factor")
    ap.add_argument("--reward", default="default", choices=sorted(REWARDS), help="reward (alive: extra task)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="", help="name of the run in runs/ (default: the world)")
    a = ap.parse_args(argv)
    goal = a.task == "goal"
    a.episodes = a.episodes or (1500 if goal else 600)
    a.steps = a.steps or (300 if goal else 250)
    name = a.name or ("goal" if goal else a.world)
    rng = np.random.default_rng(a.seed)
    hall = Hall(a.world, seed=a.seed)
    q = np.zeros((robot_mdp.N_GOAL_STATES if goal else robot_mdp.N_STATES, len(robot_mdp.ACTIONS)))
    log, start, every = [], time.time(), max(1, a.episodes // 12)
    print(f"Q-learning in the {a.world}{', a new goal every episode' if goal else ''}: {a.episodes} episodes of at "
          f"most {a.steps * DT:.0f} s, alpha {a.alpha}, gamma {a.gamma}, reward {'goal' if goal else a.reward}")
    for episode in range(1, a.episodes + 1):
        epsilon = max(0.05, 1.0 - (episode - 1) / (a.episodes / 2))
        if goal:
            alpha = max(0.02, a.alpha * (1.0 - (episode - 1) / a.episodes))
            total, steps, crashed, reached = run_goal_episode(hall, q, epsilon, alpha, a.gamma, rng, a.steps)
        else:
            total, steps, crashed = run_episode(hall, q, epsilon, a.alpha, a.gamma, rng, REWARDS[a.reward], a.steps)
            reached = False
        log.append((episode, total, steps, crashed, epsilon, reached))
        if episode % every == 0:
            last = log[-every:]
            print(f"episode {episode:4d} | return {np.mean([r[1] for r in last]):6.1f} | "
                  f"{np.mean([r[2] for r in last]) * DT:4.0f} s | crashes {sum(r[3] for r in last):3d} of "
                  f"{len(last)}" + (f" | goals {sum(r[5] for r in last):3d}" if goal else "") +
                  f" | epsilon {epsilon:4.2f} | {time.time() - start:4.0f} s", flush=True)
    if goal:
        reached, crashes, seconds = test_goals(hall, q, rng)
        print(f"\ntest without exploration: {reached} of 20 goals reached within 60 s (in {seconds:.1f} s on "
              f"average), {crashes} crashes")
    else:
        crashes, driven = test(hall, q, rng)
        print(f"\ntest without exploration: {crashes} crashes in 20 drives of 60 s, {driven:.1f} m per drive\n")
        print(policy_table(q))
    folder = paths.lab_file("runs")
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, f"q_{name}.npy"), q)
    with open(os.path.join(folder, f"learning_{name}.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "return", "steps", "crashed", "epsilon", "reached"])
        writer.writerows(log)
    plot(log, os.path.join(folder, f"learning_{name}.png"),
         f"{name}: alpha {a.alpha}, gamma {a.gamma}; test: " +
         (f"{reached} of 20 goals, {crashes} crashes" if goal else f"{crashes} of 20 crash"))
    print(f"\nwritten: runs/q_{name}.npy, runs/learning_{name}.png, runs/learning_{name}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

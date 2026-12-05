# ohm_reinforcement_learning

Lab *Reinforcement learning* for the simulator [ir-mecanum-lab](https://github.com/christianpfitzner/ir-mecanum-lab):
tabular Q-learning, first on the grid of the script, then for a robot that learns from its laser scan to drive
without touching a wall, and at last to drive to goals. Handout: [docs/rl.pdf](docs/rl.pdf), the same text in the [wiki](https://github.com/christianpfitzner/ohm-reinforcement-learning/wiki).
Questions: [Discussions](https://github.com/christianpfitzner/ohm-reinforcement-learning/discussions), category *Q&A*.

## Install

Students: fork this repository first and clone your fork instead.

```bash
cd ~/ros2_ws/src
git clone git@github.com:christianpfitzner/ir-mecanum-lab.git
git clone git@github.com:christianpfitzner/ohm-reinforcement-learning.git
cd ~/ros2_ws
colcon build --symlink-install --packages-select mecanum_lab_interfaces mecanum_lab ohm_reinforcement_learning
source install/setup.bash
```

## Run

| command | what |
|---|---|
| `python3 student/gridworld.py` | task 0: Q-learning on the grid, no ROS |
| `python3 student/train.py` | task 2: the robot learns in the course, without window; writes `runs/q_course.npy` |
| `ros2 launch ohm_reinforcement_learning rl.launch.py` | simulator in the course, monitor |
| `ros2 launch ohm_reinforcement_learning rl.launch.py world:=rooms` | the hall of lab 5, never seen in training |
| `ros2 run ohm_reinforcement_learning drive_node.py` | the learned table drives the robot |
| `python3 student/train.py --task goal` | task 4: learn to drive to goals; writes `runs/q_goal.npy` |
| `ros2 run ohm_reinforcement_learning drive_node.py --ros-args -p task:=goal` | the round of five goals in the course |
| `python3 hint.py 2.1` | the next of three hints for `STUDENT 2.1`; without a block: the hints opened so far |

Your code: `student/gridworld.py`, `student/robot_mdp.py`, `student/train.py`. `train.py --help` lists its
arguments (`--episodes`, `--gamma`, `--reward alive`, `--name`, ...). Launch arguments: `world:=`, `robot:=`,
`headless:=`, `seconds:=`.

## Parameters of the node

| parameter | default | |
|---|---|---|
| `task` | drive | drive (task 3) or goal (task 4) |
| `table` | | drives with `runs/q_<table>.npy`; empty: `course`, or `goal` for `task:=goal` |
| `goals` | the round | task 4: `[x1, y1, x2, y2, ...]` in m |
| `epsilon` | 0.0 | a random action with this probability |
| `rate` | 5.0 | decisions per second, as in the training |

## Tests

```bash
python3 check.py 2.1                              # one block; 1 a task, nothing all; in the folder
ros2 run ohm_reinforcement_learning check.py 2.1  # the same from any folder
```

On GitHub every push runs these checks too: tab *Actions*, the run, its summary (in a fork switch Actions on there once).

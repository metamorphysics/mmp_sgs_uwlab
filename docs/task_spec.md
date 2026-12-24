# The task, as the original has it and as this port has it

The original is `UW-Nut-Thread-Ur7e-v0` of SGS UW Lab: a UR7e with a Robotiq 2F-85 turns an M16 nut onto a bolt that
stands on a NIST board. It runs in Isaac Lab on Newton with the MuJoCo-Warp solver. A trained policy of this port has to
work there, unchanged, so what the policy sees and does is the original's to the number. The numbers were read from the
original while it ran (`reference/`), not from its documentation.

## Time

| | |
|---|---|
| physics substep | 1.25 ms, 8 a tick |
| tick (controller) | 10 ms, 10 a step |
| step (policy) | 0.1 s |
| episode | 160 steps, 16 s |
| contact geometry | refreshed every 4 substeps |

## What the policy does: 7 numbers

| action | meaning |
|---|---|
| 0–2 | the wrist's target: where it is now plus 0.02 m times the action, in the base's axes |
| 3–5 | and a turn of 0.02, 0.02, 0.2 rad times the action |
| 6 | below 0 closes the gripper (0.785 rad), else opens it (0) |

A spring and damper on the wrist's pose, through the Jacobian's transpose, gives the arm's torques every tick, limited
to 150 N m (first three joints) and 28 N m. Actions are not clipped.

## What it sees

The original gives its policy the last action, the joints, the wrist's pose (25 numbers), and three point clouds in the
fingertips' frame (the gripper's, the nut's and the bolt's), which go through a small network of their own (256, 128,
16) into the policy's. The nut's and the bolt's are rigid: each point is a fixed combination of the 12 numbers of a pose. The
gripper's follows from the joints, which the policy sees anyway. So that network's first layer, being linear, can only see 12 numbers a body, and the port's
policy gets those: 25 + 12 + 12, and numbers made of the same: the nut's pose in the bolt's frame (8), and 14 with
a fine scale where it matters (the nut's centre between the fingertips and over the thread's entry, each squashed at a
millimetre and a centimetre scale; how the hexagon stands to the pads). 71 in all, padded with zeros to 72.
`tools/export_policy.py` turns a trained network back into one on the original's observations; nothing is added to them.

## Reward, end, success

A step's reward is 0.1 times: 100 at success, −1 at a failure, −1e-5 |action|², −1e-4 |change of action|²,
−1e-4 |joint speeds|². There is no reward for getting closer.

- **Success** ends the episode: the nut within 0.025 rad, 2.5 mm sideways and 1 mm in height of its place on the bolt
  (its origin 12 mm up the bolt), either way up.
- **Failure** ends it: the nut far off the table, a joint at more than twice its speed limit, a state that is not finite.
- 160 steps end it (a time-out: the value function fills in).

## Where episodes start

From the original's own 32,768 recorded states (`data/reset_bank.bin`, by `reference/export_bank.py`), in three families:

| family | states | start |
|---|---|---|
| assembled | 1 | the nut on the bolt's axis, from its goal up to a few millimetres above the bolt's end |
| start grasped | 2 | in the gripper, 14–56 mm above the bolt's end, up to 30 mm beside it, tilted up to 40° |
| grasped in the air | 0 | in the gripper, more than 51 mm away |

The original draws states of medium difficulty more often: a state's weight is the square root of √((s+ε)(1−s+ε)) + ε,
s being its success rate over its last 100 episodes. Its gravity is a curriculum too: 0 until the mean of s passes 0.8,
then up to 9.81 m/s².

**The nut falls.** The gripper starts open and needs 0.3 s to close. At full gravity 98 % of the nuts "grasped in the
air" and 89 % of those "grasped" are out of it by then, in the original as in the port. So the task is: pick the nut up
from the board or the table, carry it to the bolt, find the thread, turn it down.

## The physics

Newton/MuJoCo's equations with soft contacts: per contact four rows (a friction pyramid), each a spring and damper
(`solref`, `solimp`) with a regularised force; dry friction in the joints; implicit damping. The port solves the same
equations for the same bodies in one GPU thread a world (`src/thread_world.cuh`). What it leaves out:

- the gripper's linkage is rigid (soft loop constraints in the original): one joint moves both fingers;
- the arm's links, the hand, the camera, the arm's stand and the board's other bolts and fences do not collide; the nut,
  the fingertips, the bolt, the board (top, sides and rim) and the table do;
- contacts are found by formulas for a 60° thread, a hexagonal prism and boxes instead of the original's
  distance fields of meshes. The dimensions were measured on those meshes, including the nut's 2.6 % squeeze;
- the nut's gyroscopic torque (its inertia is nearly a sphere's).

`build/parity` and `tools/compare_parity.py` compare the port with the original in formulas and motion,
`tools/transfer.sh` plays one policy from the same starts in both.

Five differences only showed when a trained policy was played from the same starts in both. Each made policies fail in
one of them and not in the other:

| what | effect | now |
|---|---|---|
| the arm's joint limits were missing | policies wound the wrist up six turns; 6 % in the original, 77–92 % in the port | limit rows as MuJoCo's, in both solvers |
| the bolt had no points where the chamfer cuts its thread | a nut set down on the bolt's end sank 0.1 mm a step instead of resting | 48 points along that edge |
| the board had no sides | a finger or nut against its side was thrown up onto it | the box's nearest face, and its rim |
| the thread touched in 4 quadrants and 2 flanks | the deepest points could line up on one diameter: the nut tilted across a thread and jammed for good in 12–16 % of the episodes, 1–2 % in the original | 6 sectors and 2 flanks, 12 contacts; 12 points a turn |
| the order of the speed limit and the fingertip's shape | small errors in fast motion and in the grip | as the original |

## Two solvers

- **Newton's method**, as the original: the training's last stage and every score use it.
- **Gauss–Seidel sweeps** over the same rows (`--sweeps`), one a substep, warm-started: the whole training loop
  runs about twice as fast (1.65 against 0.75 million steps a second on an RTX 5090). One
  sweep cannot carry the arm's force through a nut of 30 g, so in this mode the nut's inertia is 40 times larger, its
  weight unchanged. Four sweeps manage with 10 times, and make the second stage. A policy fits itself to the contacts it
  was trained with: after either stage a good half of its success is gone under Newton's method, and comes back there
  within some hundred updates.

The stock [Bullet 4](https://github.com/bulletphysics/bullet4) engine is there too (`--engine bullet`), with the same joint limits. The first complete port ran on it; the thread
kernel replaced it for speed and trains everything since.

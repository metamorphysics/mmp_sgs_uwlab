# Nut threading: fast GPU training beside the RL infrastructure you have

**Keep your RL infrastructure. Let coding agents build an optimized GPU training path beside it, on
[Metamorphysics](https://github.com/bulletphysics/metamorphysics) and [Bullet 4](https://github.com/bulletphysics/bullet4),
and bring the policy back.**

This repository is a worked example. The infrastructure is [UW Lab](https://github.com/UW-Lab/UWLab): Isaac Lab, Newton,
PyTorch. Its task `UW-Nut-Thread-Ur7e-v0` has a UR7e pick up an M16 nut and thread it onto a bolt. It keeps the two jobs it
is good at: it defines the task, and it judges the policy. Only the training runs elsewhere, in one C++/CUDA program that a
coding agent wrote under a person's direction.

[![The policy in the original environment](docs/nut_thread.jpg)](docs/nut_thread.mp4)

*The policy in the original, unmodified environment, drawn by Newton's viewer as the physics sees it: the shapes it collides
with ([film](docs/nut_thread.mp4)). The same episode [side by side](docs/nut_thread_side_by_side.mp4) with
[Metamorphysics](https://github.com/bulletphysics/metamorphysics)' path tracer.*

| | original | here |
|---|---|---|
| training | 124 h on 4 × L40S | **18.7 min on 1 × RTX 5090** |
| environment steps a second, both on one RTX 5090 | 10,000–12,000 | 330,000–1,690,000, by stage |
| success in the original environment, mean actions | **93.0 %** | 90.6 % |
| the same with the training's noise | 94.0 % | 93.3 % |

Success is over 2,048 episodes, good to about ±1.3 points. The hours are for different GPUs, and the port starts from states
the original had collected; [docs/port_report.md](docs/port_report.md) has the fine print.

## How the two fit together

```
   your RL infrastructure                                  the optimized path
   (Isaac Lab, UW Lab, PyTorch: unchanged)                 (C++/CUDA, one program on the GPU)

   the task: constants, start states, recorded   ----->    physics, observations, rewards and PPO
   episodes to compare with                                in one loop: minutes instead of days
                                                                        |
   the verdict: the same success test as ever    <-----    the policy, as one on your own observations
```

To do the same with a task of yours, give a coding agent the environment, this repository, and these steps. Each one ends in
a number the agent can check by itself:

1. **Read the task from the running environment**, not from its documentation: every constant, and recorded episodes
   (`reference/`).
2. **Port it on stock [Bullet 4](https://github.com/bulletphysics/bullet4) with its PPO,
   [`mmp_ppo`](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo),** and compare single steps until the formulas agree (`build/parity`).
3. **Train, and score in the original at once.** Play one policy from the same starts in both; where the outcomes differ, the
   physics differs (`tools/transfer.sh`). This found nearly every mistake.
4. **Then make it fast**, one measured change at a time. Here a physics kernel for this one scene gave 7 times, more worlds
   3.6 times, and cheaper physics in the early stages up to 3.8 times.
5. **The original environment has the last word** on every result.

## Build

Linux, an NVIDIA GPU, a CUDA toolkit, CMake 3.24 or newer, git and a C++17 compiler. Tested on Ubuntu 24.04 with CUDA 13.4, GCC 14
and an RTX 5090.

```bash
export PATH=/usr/local/cuda/bin:$PATH        # if nvcc is not found
cmake -B build && cmake --build build -j
```

The first command fetches fixed versions of [Bullet 4](https://github.com/bulletphysics/bullet4) (which has `mmp_ppo`) and [CUTLASS](https://github.com/NVIDIA/cutlass)
into `build/_deps`. For copies you have already, add `-DFETCHCONTENT_SOURCE_DIR_BULLET4=/path/to/bullet4` or
`-DFETCHCONTENT_SOURCE_DIR_CUTLASS=/path/to/cutlass`. For another GPU than the one in the machine, add its architecture, such as
`-DCMAKE_CUDA_ARCHITECTURES=89`.

## Play it, and get in its way

```bash
build/play                                   # the policy live, in Bullet 4's example browser
build/play --episodes 2048                   # no window: its success rate, in about 5 seconds
```

[![The policy in Bullet 4's example browser](docs/play.jpg)](src/nut_thread_example.cpp)

Right-drag pulls the nut out of the hand, shoves the arm, or slides the board away while the policy threads. "Evaluate" scores
the policy on 2,048 episodes beside the one you watch. Both commands take a checkpoint of your own as the first argument;
`--robots 16` shows more of them, `--viewer pathtracer` draws them with the path tracer, `--help` lists the rest.

This is the port's own physics: quick to try, and no UW Lab needed. It gives the policy 90.8 % (32,768
episodes, mean actions), close to the original environment's 90.6 %. That one is the number that counts; how to get it is below.

The window is a normal `b4::Example` ([`src/nut_thread_example.cpp`](src/nut_thread_example.cpp)) in the stock
[example browser](https://github.com/bulletphysics/bullet4/tree/main/examples/browser). `-DNUT_THREAD_WINDOW=OFF` builds
`play` without it, for a machine with no screen.

## Train

```bash
tools/recipe.sh mine 5                       # all five stages, seed 5, into runs/mine_1 ... runs/mine_5
```

It uses GPU 0, or the one in `CUDA_VISIBLE_DEVICES`. The last stage has 65,536 worlds; the fourth is already as good within the
error of the test, after 11.7 minutes.

## Score it in the original environment

This is the only part that needs UW Lab, [installed](https://uw-lab.github.io/UWLab/) with its Python environment active. The scores above are
from its commit `6caedf0`.

```bash
export UWLAB_ROOT=/path/to/UWLab
tools/score_original.sh policies/nut_thread/005650.ckpt 2048 2 0        # episodes, seed, 1 = with the training's noise
```

## What is where

| | |
|---|---|
| `src/train.cu`, `env.cu`, `task.cuh` | the trainer, the episodes, the task's formulas |
| `src/thread_world.cu`, `.cuh` | the physics for this scene: Newton's method and Gauss–Seidel sweeps |
| `src/bullet4_world.cu` | the first port's physics, stock Bullet 4 (`--engine bullet`) |
| `src/play.cpp`, `player.cu`, `nut_thread_example.cpp` | the policy at work: scored, or live in Bullet 4's example browser |
| `src/bridge.cu` | the scripted demonstrations |
| `src/parity.cu`, `replay.cu`, `bench.cu`, `probe.cu` | checks against the original, replays of recorded episodes, timings |
| `reference/` | what runs in the original environment: recording from it, scoring in it |
| `tools/` | the recipe, comparisons, the films |
| `generated/`, `data/reset_bank.bin` | the scene and the start states, taken from the original |
| `policies/nut_thread/` | the policy in the table: checkpoint, and the same for UW Lab (`policy.npz`) |

- [docs/port_report.md](docs/port_report.md): results, every step, and everything that was tried
- [docs/metamorphysics_acceleration.md](docs/metamorphysics_acceleration.md): where the speed comes from, and what stock Bullet 4 could use
- [docs/task_spec.md](docs/task_spec.md): the task and the physics, number by number
- [docs/ptxas_bug/](docs/ptxas_bug/README.md): a compiler bug that crashes the physics kernel without fast-math, with a one-file example

## Licence

[BSD 3-Clause](LICENSE), the same as the original: [UW Lab](https://github.com/UW-Lab/UWLab) by the UW Lab Project Developers,
which the task, its scene and the start states come from. What comes from others is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

[Bullet 4](https://github.com/bulletphysics/bullet4), with [`mmp_ppo`](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo), and [Metamorphysics](https://github.com/bulletphysics/metamorphysics)
are projects of their own, under Apache 2.0. Questions and changes to the physics engine, the learner or the path tracer belong there.

## Citation

If you use this repository, Metamorphysics or Bullet 4, please cite:

```bibtex
@misc{coumans2026metamorphysicsgpuphysicsengine,
      title={Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics},
      author={Erwin Coumans and Eric Heiden and Stan Birchfield},
      year={2026},
      eprint={2612.29337},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.29337},
}
```

# Threading a nut in 19 minutes: how the port was made, and everything that was tried

The task is `UW-Nut-Thread-Ur7e-v0` of SGS UW Lab: a UR7e with a Robotiq 2F-85 gripper picks up an M16 nut and turns it
onto a bolt. The original trains in Isaac Lab on Newton with PyTorch. This port trains it in one C++/CUDA program with
[Metamorphysics](https://github.com/bulletphysics/metamorphysics)' PPO ([`mmp_ppo`](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo)) and a physics kernel of its own; no PyTorch, Isaac Lab or Newton. The policy goes back
into the **unmodified original environment**, and every score called "original" below was measured there.

- What the task is, number by number: [task_spec.md](task_spec.md)
- Where the speed comes from, measured one change at a time: [metamorphysics_acceleration.md](metamorphysics_acceleration.md)
- The films: [nut_thread.mp4](nut_thread.mp4) (the port's policy in the original environment, drawn by Newton's viewer: the
  shapes the physics collides with), and the same episode [side by side](nut_thread_side_by_side.mp4) with Metamorphysics'
  path tracer

## 1. Result

All on the same 2,048 starts, drawn evenly from the original's own bank, at full gravity, one episode each:

| policy | trained with | samples | mean actions | with its training noise |
|---|---|---|---|---|
| the authors' published expert | 4 × L40S, 124 h | 16.8 billion | **93.0 %** | 94.0 % |
| **this recipe, from nothing (seed 5)** | 1 × RTX 5090, **18.7 min** | 0.90 billion | 90.6 % | 93.3 % |
| the same after its fourth stage | 11.7 min | 0.69 billion | 89.5 % | 93.3 % |
| stages 1–4, seed 4 | the GPU was shared | 0.65 billion | 90.9 % | **95.1 %** |
| stages 1–4, seed 1 | the GPU was shared | 0.69 billion | 91.0 % | 92.2 % |
| the longest line of development runs (`f1`) | the GPU was shared | ~1.2 billion | 90.1 % | **95.3 %** |

With 2,048 episodes a score is good to about ±1.3 points (95 %).

The original's published 94 % is the mean of its training statistics, so it includes the training's random actions: the
checkpoint's own record says 93.9 %, and this evaluation gives 94.0 %. **With noise the port is level with it. With mean
actions, the way a policy is normally deployed, the recipe is still about 2 points behind.** About 1 % of the episodes
end in a blow-up of the original's solver and count as failures for everybody.

## 2. Speed-up

| | original | port | factor |
|---|---|---|---|
| whole training, as each was run | 124 h on 4 × L40S | 18.7 min on 1 × RTX 5090 | **~400 × shorter** |
| GPU time | 496 GPU-hours | 0.31 GPU-hours | ~1,600 × less |
| environment steps a second, both on one RTX 5090 | 10,000–12,000 | 800,000 on average | **~70 ×** |
| samples needed | 16.8 billion | 0.90 billion | ~19 × fewer |
| the same training on one RTX 5090 | 16–19 days (extrapolated) | 18.7 min | 1,250–1,500 × |

What to keep in mind:

- The first two rows compare different GPUs. The third is measured on the same one. The last multiplies the original's
  measured speed by its published number of samples; nobody ran it for 16 days.
- The end results are close but not equal (section 1).
- The port's 18.7 minutes include a last stage during which somebody else's training shared the GPU. The first four
  stages (11.7 min) ran alone. At its undisturbed speed the fifth would have taken about 5 minutes instead of 7.
- 124 h was read from the authors' published training curve. The original's speed is from our own run with 4,096
  environments: 11–13 s for an update of 131,072 steps.
- The recipe starts from the original's bank of 32,768 start states, which the original environment had collected.

### Where the time goes: the recipe, seed 5

| stage | physics | worlds × steps | updates | steps/s | done after |
|---|---|---|---|---|---|
| 1 | 1 Gauss–Seidel sweep, nut inertia × 40 | 16,384 × 8 | 3,000 (stops by itself) | 1.69 M | 4.0 min |
| 2 | 4 sweeps, inertia × 10 | 16,384 × 8 | 1,000 | 1.26 M | 5.7 min |
| 3 | Newton's method | 16,384 × 8 | 750 | 0.47 M | 9.3 min |
| 4 | Newton, less entropy | 16,384 × 8 | 500 | 0.45 M | 11.7 min |
| 5 | Newton, large batches | 65,536 × 8 | 400 | 0.71 M alone, 0.33–0.72 M here | 18.7 min |

Making the scripted demonstrations takes another 10 seconds, once.

## 3. How to run it

```bash
cmake -B build && cmake --build build -j
tools/recipe.sh mine 5                                      # all five stages, into runs/mine_1 … runs/mine_5
export UWLAB_ROOT=/path/to/UWLab                            # and its Python environment active
tools/score_original.sh $(ls runs/mine_5/*.ckpt | tail -1) 2048 2 0   # in the original (last: 1 = with noise)
```

Building needs what the [README](../README.md) lists. Only `score_original.sh` and the scripts in `reference/` need the original,
https://github.com/UW-Lab/UWLab, at commit `6caedf0` for these scores. The films, one recorded episode drawn twice:

```bash
R=$PWD; mkdir -p runs/video; cd $UWLAB_ROOT                               # the first two in the original's environment
python $R/reference/record_video.py $R/policies/nut_thread/policy.npz $R/runs/video/poses.npz
python $R/reference/export_visuals.py $R/runs/video/visuals.npz           # the original's meshes and materials
python $R/reference/film_newton.py $R/runs/video/poses.npz $R/runs/video/newton.mp4 --episode 4   # by Newton's viewer
cd $R; python tools/render_video.py runs/video/poses.npz runs/video/visuals.npz runs/video/traced.mp4 --episode 4 --samples 24 \
    --follow 0.4 --hull left_inner_finger right_inner_finger      # with metamorphysics' path tracer
tools/compose_films.sh runs/video/newton.mp4 runs/video/traced.mp4 docs    # captions, side by side, the picture
```

`film_newton.py` given a policy instead of `poses.npz` runs it in the original and films an episode of its own.

The recipe's policy is in this repository. The other two were development runs and are not:

| checkpoint | SHA-256 |
|---|---|
| `policies/nut_thread/005650.ckpt` (the recipe, seed 5) | `19fe85b9a2ddc6b5f780b7aa12adb1477a39c9562c4735076664477d0dda2a36` |
| stages 1–4, seed 4 | `3e8b7ccc8f94286193a4878cf47104482cd10d4ba0c7bd016e9638caf8464f47` |
| `f1` | `610ccfa4e6af3be8c5794e4b06801fbd8b575dd0bb82978ffdd2804ad5199959` |

## 4. The steps, in order

1. **Install and run the original.** 4,096 environments on an RTX 5090: 10–12 thousand steps a second, 98 % of
   the time spent simulating. After 1,250 updates (4 h) it threaded 57 % of the nuts that began on the bolt and none of the others.
2. **Audit it while it runs.** Every constant of the task was read from the live simulation, not from the documentation,
   and recorded with test episodes to compare with.
3. **First complete port on stock [Bullet 4](https://github.com/bulletphysics/bullet4)** (its
   [`nist_nutbolt`](https://github.com/bulletphysics/bullet4/tree/main/examples/nist_nutbolt) example as the starting point): task, observations,
   rewards and PPO in one CUDA graph. The task's formulas matched the original to 3·10⁻⁶. About 18,700 steps a second on
   a shared GPU, 97 % of it physics: a nut thread made of convex pieces means hundreds of contact pairs a world.
4. **A physics kernel for this one scene** (`src/thread_world.cuh`): one GPU thread a world, the state in registers, 6 arm
   joints + 1 gripper joint + the nut, contacts from formulas for the thread, the hexagon and the boxes, the original's
   own soft contacts solved by Newton's method. Training runs 7 times faster than with the stock engine and the same 4,096 worlds,
   15 to 24 times with the 16,384 to 65,536 it can take, and it is closer to the original.
5. **First policies, first transfer.** What worked in the port did much worse in the original. Playing one policy from
   identical starts in both showed why, five times over (section 5).
6. **Gauss–Seidel sweeps** as a fast early stage, Newton's method as the last one: the physics curriculum.
7. **What the task really is.** The gripper starts open and needs 0.3 s to close. At full gravity 98 % and 89 % of the
   nuts in the two "grasped" families have fallen out by then, in the original too. So the policy must learn to pick a
   nut up from the board, which it never finds by chance. This called for demonstrations (section 6).
8. **Closing the gap** to the published expert, then making the training reliable for any seed and running it from nothing.

## 5. Making the physics agree

The test that found nearly everything: record a trained policy's episodes in the original, then play the same policy from
the same starts in the port. Comparing single steps from recorded states then points at the cause.

| difference | how it showed | after the fix |
|---|---|---|
| speed limits applied in the wrong order; fingertip modelled as a box | 33 % in the original, 50 % in the port, same starts | 34 % in the port |
| no joint limits on the arm | the policy wound its wrist up 6.6 turns: 77–92 % in the port, **6 %** in the original | equal joint angles at the limit |
| no contact points where the bolt's chamfer cuts its thread | nuts resting on the bolt's end sank slowly | they rest |
| the board had no sides or rim | large arm errors in 28 % of the steps with a finger at the board | 0.3 % |
| thread contacts in only 4 sectors | the nut tilted and jammed for good in 12–16 % of the episodes, 1–2 % in the original | 6 sectors × 2 flanks: as often as in the original |

With the final kernel one policy scores 88.3 % in the original and 86.5 % in the port from the same assembled starts, and
75.6 % and 76.6 % from grasped ones.

**Still different:** the gripper's linkage is rigid; the arm, hand and camera do not collide with anything, nor the nut
with the board's other bolts and fences; the nut has no gyroscopic torque. The original's solver blows up in ~1 % of the
episodes, the port's does not.

**The same in both, and not like a real gripper:** a fingertip collides as the convex hull of the Robotiq pad's mesh, which
fills a recess up to 7 mm deep in the back of the pad. The policy turns the nut with the back of a finger: over 12 filmed
episodes 23 % of the fingertips' contacts with the nut are more than 1 mm from the pad's real surface, 13 % more than 3 mm.
The films therefore draw the pads as these hulls. Nothing else in them stands apart where it touches: the pads and the nut
sink into each other by 0.05 mm as a rule and 0.9 mm at most, and the nut rests on the table and on the bolt without a gap.

## 6. What was tried in training

### Kept

| idea | effect |
|---|---|
| start states from a scripted demonstrator (`src/bridge.cu`) | pick-ups are learned at all; without them never |
| start states after the nut's fall | no time wasted on falling |
| draw start states of medium success (`--focus 16`) | training stays at the edge of what the policy can do |
| derived inputs with a fine scale near the grip and the thread | the policy sees tenths of a millimetre; computed from the original's own observation |
| end an episode 25 steps after the nut is lost (training only) | no time spent on episodes that cannot succeed any more |
| limits on the policy's noise (0.1–10) | no more collapses or explosions of the learner |
| full gravity from the start | the nut falls before the gripper has closed; a policy has to learn from the start what to do then |
| three physics stages: 1 sweep, 4 sweeps, Newton | the first 70 % of the updates run 2.7 to 3.6 times faster than Newton's method does with the same batch |
| high entropy (6e-3) until well into the Newton stage, then 1e-3 | see "the detour" below |
| large batches only at the end | early they are slower; at the end +1 point with mean actions, none with noise |
| a learning rate of its own for the critic (1e-3) | about +1 point after 200 Newton updates |
| wrap the demonstrations' wrist angles, end episodes that wind the wrist beyond 4.5 rad | policies ratchet instead of winding up to the joint's limit (see below) |
| spread demonstrated states evenly over the time left, judge them by their neighbours' success | all four seeds learn the pick-up; before, some never did |
| stage 1 ends when 70 % of the hardest family succeeds | no fixed number of updates to guess |

### Dropped

| idea | why |
|---|---|
| reward shaping by distance | made the policy timid |
| zero gravity first, as the original | what it learned did not carry over to full gravity |
| a bias that keeps the gripper closed at first | no help |
| bridging states from random motion | did not help; scripted demonstrations did |
| imitating the demonstrations before PPO (`--clone`) | no better start |
| low entropy from the beginning | seeds got stuck before the first pick-up |
| large batches from the beginning | slower by the clock |
| a last stage with little noise (std ≤ 0.3, no entropy bonus) | +1 point for one good policy, but in the recipe it lost 2 to 3 points |
| higher KL targets (0.02, 0.04), γ = 0.98 or 0.97, 32,768 × 16 batches | within a point of the baseline, or worse |
| one sweep with the nut's real inertia | a light nut between heavy fingers: the contacts give way, 0–2 % |
| one contact refresh a tick; and with half the substeps as well | a policy that scores 58 % gets 22 %; 7 % |

### Two lessons that cost the most time

**The demonstrator taught a bad habit.** A run from nothing stopped at 84 % while an earlier line of runs had reached 92 %
in the port. The difference: the new policy turned its wrist one way until the joint's limit and was stuck there; the
better one ratchets to and fro. The scripted demonstrator itself wound its wrist up, and 27 % of its states were beyond
3.5 rad. A wrist turned by a whole turn is the same pose, so wrapping the angles lost nothing. No seed has wound up since.

**The detour of the shorter recipe.** To save time we had cut the high-entropy phase and gone straight to large batches with
low entropy. That run used 520 million Newton samples and stopped at 83 % in the port. Going back to small batches, high
entropy first, reached 91–93 % with 164 million.

## 7. What was tried for speed

In full, with all measurements and what stock Bullet 4 could use: [metamorphysics_acceleration.md](metamorphysics_acceleration.md).

| kept | effect |
|---|---|
| the whole update as one CUDA graph | none measurable: launching kernel by kernel is as fast here |
| 16-bit (BF16) networks with fused activations, minibatches written in place | 1.25 times faster training with one sweep; learning is now 5 to 9 % of the time with Newton's method, 19 % with one sweep |
| short rollouts, many worlds (16,384 × 8) | as many samples an update as 4,096 × 32, but the GPU is filled |
| worlds sorted by how many Newton steps they needed last | +5 to 17 % with sweeps; with Newton +11 % at 131,072 worlds but **−6 % at 16,384** |
| 72 inputs instead of 1,177 | the nut's and the bolt's point clouds are rigid, so they carry 24 numbers |
| fast-math, a bracketed line search, 1.0–1.9 Newton steps a substep | |

| dropped | why |
|---|---|
| limiting the kernel's registers (96–168) | spills: 1.1 to 1.9 times slower with Newton |
| one flat Newton loop over the substeps | 1.5 % faster, and it exposed a compiler bug (section 8) |
| a smaller network at first | equal learning, but learning was not where the time went |

Not done yet: merging the first pass with the sweep, dropping thread points that cannot touch, sorting by contact
situation, growing the network.

## 8. Bugs found on the way

- **mmp_ppo, direct minibatches:** they write observation rows of a multiple of 4 numbers, the networks read rows of a
  multiple of 8. Any other width scrambles the inputs without a word. Here the rows are padded to 72; the library is
  untouched. Worth fixing there.
- **mmp_ppo had no log-std policy head** as the original uses; without it the noise collapsed and training diverged. Added
  as a patch (`patches/mmp_ppo_log_std_head.patch`).
- **nvcc/ptxas 13.4:** in one variant of the kernel a constant argument was put in a register shared by the whole warp
  and overwritten in a branch, and worlds then read each other's memory. Worked around; `build/bench` checks that a
  world's result has the same bits whatever its neighbours do. The same bug crashes the kernel when it is built without
  fast-math; example and report: [ptxas_bug/](ptxas_bug/README.md).
- **An exported model file was stale:** it predates the motor inertia the environment sets at run time, so limits built
  from it were far too stiff.

## 9. Ways in which the training differs from the original's

The scores do not depend on these: they are measured in the original as it is.

- Demonstrated and post-fall start states, a sharper sampler, early ends for lost nuts and wound-up wrists.
- Full gravity throughout; a nut with 40 and 10 times its inertia (not its weight) in stages 1 and 2.
- The policy reads the nut's and bolt's poses rather than point clouds, plus numbers derived from them;
  `tools/export_policy.py` turns it back into a policy on the original's 1,177 inputs, adding no information.
- 8 steps an update instead of 32, limits on the noise, another normalizer warm-up.

## 10. What is not finished

- **The fifth stage hardly pays:** 37 % of the time for a gain within the measurement error (89.5 → 90.6 % with mean actions, 93.3 % both times with
  noise). Stopping after the fourth takes 11.7 minutes, 636 times less than the original's 124 hours.
- **Mean actions are ~2 points behind the published expert.** Most failures are nuts held slightly tilted over the bolt when
  the time runs out. A policy without noise can freeze there; a little noise frees it.
- **Seeds:** the five-stage recipe has run from nothing once (seed 5). Stages 1–4 with the same settings ran for seeds 1
  and 4, sharing the GPU, and stage 1 for four seeds. A run on a completely free GPU is still to be timed.
- **Some checks were not done:** pick-up errors by contact situation, arm errors by joint, and hardware counters, which need
  administrator rights.
- **Many speed measurements were made on a shared GPU.** The recipe's first four stages and the numbers marked "alone" were not.
- The films leave out two posts and the top of the table's frame, which stand before the camera and touch nothing.

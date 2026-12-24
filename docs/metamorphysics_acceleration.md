# Where the speed comes from

The nut-threading policy trains in 18.7 minutes on one RTX 5090; the original took 124 hours on four L40S. This document takes that apart:
what each change gives by itself, what gave nothing, and what stock
[Bullet 4](https://github.com/bulletphysics/bullet4) could use. How the port was made and how good the policy is:
[port_report.md](port_report.md).

**In short**

- **It is the physics kernel.** With the same 4,096 worlds, a kernel written for this scene trains 7 times faster than stock Bullet 4, and it
  can fill the GPU with more worlds: 24 times with 65,536.
- **Cheaper physics early on** gives another 2.8 to 3.8 times for the first two stages. Only the last stages need Newton's method.
- **Recording everything as one CUDA graph gives nothing here** (under 1 %), nor do fewer registers or sorting more often.
- **Sorting worlds by cost is not always a gain:** with Newton's method and 16,384 worlds, as in stages 3 and 4, it costs 6 %.

## 1. The whole training loop, one change at a time

Environment steps a second, learning included, 8 steps an update, same policy and start states, on a free RTX 5090.

| physics | 4,096 worlds | 16,384 | 65,536 | 131,072 |
|---|---:|---:|---:|---:|
| the original (Isaac Lab, Newton, PyTorch) | 10,000–12,000 | | | |
| stock Bullet 4 | 29,400 | | | |
| our kernel, Newton's method | 198,900 | 451,300 | 709,700 | 772,900 |
| our kernel, 4 Gauss–Seidel sweeps | | 1,252,100 | | |
| our kernel, 1 sweep | 645,000 | 1,701,300 | 2,254,300 | |

| one change | from | to | gain |
|---|---:|---:|---:|
| stock Bullet 4 → our kernel (4,096 worlds, Newton) | 29,400 | 198,900 | **6.8 ×** |
| 4,096 worlds × 32 steps → 16,384 × 8, the same batch (Newton) | 199,400 | 451,300 | **2.3 ×** |
| the same with 1 sweep | 656,600 | 1,701,300 | **2.6 ×** |
| Newton → 4 sweeps (16,384 worlds) | 451,300 | 1,252,100 | **2.8 ×** |
| Newton → 1 sweep | 451,300 | 1,701,300 | **3.8 ×** |
| FP32 → BF16 networks (1 sweep) | 1,339,900 | 1,680,000 | 1.25 × |
| shuffled → direct minibatches (1 sweep) | 1,680,000 | 1,701,300 | 1.01 × |
| launching kernel by kernel → one CUDA graph (Newton / 1 sweep) | 447,700 / 1,707,200 | 451,300 / 1,701,300 | none |

The graph gives nothing because this loop is compiled code that launches few, long kernels: the GPU never waits for the CPU either way.

**Samples count too.** The recipe needs 0.90 billion steps, the original 16.8 billion, 19 times more. That comes from the start states and
the demonstrations, not from faster code (port_report.md, section 6).

## 2. Where the time goes

| | acting | physics | the task | learning, an update | physics' share |
|---|---:|---:|---:|---:|---:|
| | ms a step | ms a step | ms a step | ms | |
| stock Bullet 4, 4,096 worlds | 0.09 | 135.0 | 0.10 | 4.5 | 99 % |
| Newton, 16,384 | 0.17 | 34.5 | 0.06 | 14.3 | 94 % |
| Newton, 65,536 | 0.62 | 83.4 | 0.11 | 63.9 | 91 % |
| 4 sweeps, 16,384 | 0.17 | 11.0 | 0.06 | 14.3 | 84 % |
| 1 sweep, 16,384 | 0.18 | 7.6 | 0.07 | 14.3 | 79 % |

Even now the physics is 79 to 94 % of the time. Faster networks can gain at most a fifth, and only in the sweep stages.

## 3. Why our kernel is fast

- **One GPU thread a world**, its state in registers and on its stack. Nothing is exchanged between threads, there are no contact buffers to fill, sort and
  read back, and a whole policy step of 10 ticks is one launch. Stock Bullet 4 needs about 210 launches a tick. (Four threads a world were 1.5 times slower
  at 16,384 worlds; they win only up to about 4,096.)
- **Contacts from formulas.** The thread is points against a screw surface, the nut a hexagonal prism. Stock Bullet 4 has the same parts as convex
  pieces and tests 464 pairs of them in each world and tick, finds 70 contact manifolds and keeps 17. We have 9 to 16 contacts.
- **A small, dense Newton solver** for 13 degrees of freedom: 2 to 3 steps a substep, started from the last solution.
- **Many worlds.** With 512 worlds a step takes 12.4 ms, with 16,384 only 23.3 ms.

The kernel alone, in million environment steps a second:

| worlds | 1,024 | 4,096 | 16,384 | 65,536 | 131,072 | 262,144 |
|---|---:|---:|---:|---:|---:|---:|
| Newton | 0.08 | 0.29 | 0.70 | 1.49 | 1.89 | 2.26 |
| 1 sweep | 0.20 | 0.78 | 2.59 | 4.84 | 5.60 | 5.89 |

This benchmark flatters the kernel. It plays a trained policy, with 9 contacts and 2.1 Newton steps; in training, with start states chosen to be
difficult, there are 16 and 3.0, and a step takes 1.5 to 1.9 times as long.

## 4. Sorting worlds by cost

32 worlds share a warp and wait for the slowest. Sorting puts worlds of like cost together. Whole training loop, steps a second:

| physics | worlds | not sorted | sorted | sorting |
|---|---:|---:|---:|---:|
| Newton | 16,384 | **480,600** | 451,200 | **−6 %** |
| Newton | 65,536 | 685,700 | **695,700** | +1.5 % |
| Newton | 131,072 | 696,900 | **776,900** | +11 % |
| 4 sweeps | 16,384 | 1,204,800 | **1,261,500** | +5 % |
| 1 sweep | 16,384 | 1,611,000 | **1,712,300** | +6 % |
| 1 sweep | 65,536 | 1,916,400 | **2,236,100** | +17 % |

The rows with Newton or 1 sweep at 16,384 are the mean of two runs that agree to 0.6 %; the others were run once.

**Why it can cost time.** 16,384 worlds are 512 warps, about three for each of the GPU's 170 processors, so they all run at once and the step ends with
the slowest one. Sorting lowers the average warp by 37 %, but it gathers the 32 most expensive worlds in one warp, and that one gets 13 %
slower; in the kernel's own benchmark the step takes 13 % longer. With more worlds than the GPU can hold, the average counts, and sorting wins.

**So:** sort always with sweeps, with Newton only from 65,536 worlds. The recipe still sorts everywhere; not sorting in stages 3 and 4 would save
about 20 seconds.

## 5. Tried for speed, and what came of it

| tried | result |
|---|---|
| fewer registers a thread (168 / 128 / 96 instead of 255) | slower by 10 / 22 / 35 % with 16,384 worlds and Newton, up to 48 % with 65,536 |
| sorting again within a step | no gain |
| one flat loop over all Newton steps | 1.5 % |
| at most 8 / 4 / 2 Newton steps | 1.2 / 1.4 / 2.2 × faster, but 1 / 16 / 56 % of the substeps are cut short. 8 may be worth a try; not trained with |
| looking for contacts once a tick instead of twice (1 sweep) | 1.6 × faster, but a policy that scores 58 % gets 22 % |
| and with half the substeps | 2.0 × faster; the policy gets 7 % |
| fast-math | 5 to 20 % in earlier versions of the kernel. Not measured again: without it the compiler makes a kernel that crashes (section 8) |

## 6. The recipe, stage by stage

| stage | physics | steps/s | minutes | success in the original after it (mean actions / with noise) |
|---|---|---:|---:|---|
| 1 | 1 sweep, nut inertia × 40 | 1.69 M | 4.0 | |
| 2 | 4 sweeps, × 10 | 1.26 M | 1.7 | |
| 3 | Newton | 0.47 M | 3.6 | |
| 4 | Newton, less entropy | 0.45 M | 2.4 | 89.5 / 93.3 % |
| 5 | Newton, 65,536 worlds | 0.33–0.72 M (shared GPU) | 7.0 | 90.6 / 93.3 % |

**Stage 5 is poor value.** It takes 37 % of the time, and its gain is within the ±1.3 points that 2,048 episodes can resolve. Stopping after stage 4
gives a policy that is as good, as far as we can tell, in 11.7 minutes: 636 times shorter than the original's 124 hours instead of 400.

## 7. What stock Bullet 4 can use

Kernel times of stock Bullet 4 on this task, 4,096 worlds, 14.0 ms a tick (`nsys`):

| | share |
|---|---:|
| collision of the convex pieces (separating axes 26 %, clipping 9 %, finding pairs 3 %, the rest) | 42 % |
| solver passes, 48 launches a tick, and the robots' own | 39 % |
| sorting, reducing, batching and preparing contacts | 11 % |
| all else | 8 % |

**Worth doing**, the surest first:

1. **Two fixes in [`extras/mmp_ppo`](https://github.com/bulletphysics/bullet4/tree/main/extras/mmp_ppo)** (Bullet 4's copy has both problems; read in the source):
   - Direct minibatches scramble the inputs for some observation widths. Rows are written in multiples of 4 numbers and read in multiples of 8, so
     a width that is 1 to 4 above a multiple of 8 (33 to 36, say) goes wrong without a word. Pad the rows to 8, or refuse such widths.
   - There is no state-dependent log-std head, which this task needs. `patches/mmp_ppo_log_std_head.patch` applies cleanly (dry run).
2. **A screw thread as a shape of its own**: nut and bolt as points against a signed distance, as `threadContacts()` does here. It removes most of the
   464 pairs a world. If collision cost nothing, a tick would be 1.7 times faster; fewer contacts also help the solver and the sorting. Bullet 4's own
   distance fields ([`examples/sdf_gear`](https://github.com/bulletphysics/bullet4/tree/main/examples/sdf_gear)) and the screw joint of [`examples/nist_nutbolt`](https://github.com/bulletphysics/bullet4/tree/main/examples/nist_nutbolt) go the same way; we have not tried either on this task.
3. **Solve a small world in one launch.** Robots that touch nothing movable already get all their push passes in one launch (`solveIsolatedKernel`). A robot
   with a nut in its hand does not, although in training no other robot can touch that nut. Extending it to "a robot and the bodies only it can
   touch" goes for the 39 %. An idea; not measured.
4. **Dry friction in the robot's joints**, and friction by the larger of two coefficients instead of the product. For accuracy, not for speed: the port
   had to add both around the engine to match the original.

**Not worth it:**

- **Fast-math: +3 %** (29,300 → 30,200), and it would end Bullet 4's reproducible results: approximate division and square root, tiny numbers rounded
  to zero, and operations reordered as the compiler likes. The CPU cannot repeat any of that bit by bit.
- **More worlds:** 15,800 / 23,000 / 29,400 / 32,000 steps a second with 1,024 / 2,048 / 4,096 / 8,192. It is nearly full at 4,096, and 8,192 take 15 GB.
- **A CUDA graph:** it has one already, and its kernels keep the GPU 99 % busy.
- **Sorting worlds by cost:** its threads work on pairs and contacts, not on worlds.

All of 2 and 3 together cannot exceed about 5 times (collision and solver are 81 %), and general code will not get there. The rest of the 24 times is what
a kernel for one scene can do and an engine cannot.

## 8. A compiler bug to know about

Without fast-math our kernel crashes. The cause is `ptxas`, not the source: it keeps an address in a register that a warp's 32 threads share, and a branch
that only some of them take overwrites it. Versions 12.8 to 13.4 do it. A one-file example and the report are in
[ptxas_bug/](ptxas_bug/README.md); it has not been filed yet.

- The build that trained the policies is not affected: no memory errors under `compute-sanitizer` (sweeps: 4,096
  worlds, 10 ticks; Newton: 1,024 worlds, 2 ticks), no finding by
  `tools/check_uniform.py`, and a world has the same bits whatever its neighbours do.
- `src/thread_world.cu` now refuses to compile without fast-math. After changing the kernel or the compiler, run
  `cmake --build build --target check_uniform`.
- **Open for Bullet 4:** it is compiled without fast-math. We have seen no crash there. The checker reports many places in it, most of them probably harmless, because
  it cannot tell when a warp's threads always go the same way. So this says nothing for or against.

## 9. How it was measured

- RTX 5090, driver 610.57.04, CUDA 13.4, nobody else on the GPU, 24 December 2026. The recipe's stage 5 shared its GPU.
- Whole loop: `build/train` continuing from `policies/nut_thread/005650.ckpt`; the second half of each run counts. Runs are 3 to 15 seconds, enough for speed and not
  for learning; differences below 1 % mean nothing.
- Kernel alone: `build/bench --policy policies/nut_thread/policy.net --noise 4 --every 10`, the best tenth of 15 steps; `--ticks 10 --group 0|1` for sorting.
- The original's speed is from our own run with 4,096 environments; its 124 hours are from the authors' published training curve.

## 10. Next

1. No sorting for Newton below 65,536 worlds (+6 %), and a cap of 8 Newton steps (up to
   +19 % in the kernel's benchmark). The cap needs a check in the original.
2. Drop stage 5, or replace it by something that helps with mean actions.
3. Thread points that cannot touch are still computed; skipping them has not been tried.

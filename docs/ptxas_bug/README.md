# ptxas: a divergent branch overwrites a uniform register that the other branch still needs

A bug report, ready to file. `repro.cu` (one file, no dependencies) is all that is needed. Not submitted yet.

**Versions:** nvcc and ptxas 13.4.59, `sm_120` (GeForce RTX 5090), driver 610.57.04, Linux x86-64.
The same PTX gives the same faulty code with ptxas 12.8.93, 12.9.86 and 13.4.92 (seen in the disassembly, not run; for the
12.x versions the PTX's version line was lowered).

```bash
nvcc -O3 -arch=sm_120 -std=c++17 repro.cu -o repro
./repro 32      # 32 threads a block: an illegal memory access was encountered
./repro 1       # 1 thread a block: no error
```

**Expected:** no error in both cases, as with `-Xptxas -O0` and with `-prec-div=false`.

**What goes wrong.** `nutFinger()` is not inlined. It calls `clip()`, which writes to a local array `out[12]`; every write is guarded by
`m < 12`. ptxas keeps a base address for the array in a uniform register, of which a warp has one:

| address | instruction | |
|---|---|---|
| `0x2220` | `UIADD3 UR7, UPT, UPT, UR6, -UR7, URZ` | UR7 = the stack address, for all threads of the warp |
| `0xa600` | a branch that depends on each thread's data | the warp splits |
| `0xba20` | `UMOV UR7, 0x44778010` | one side needs the float constant 990.001 and puts it in UR7 |
| `0x2bbb0` and others | `IMAD R26, R31, R26, UR7`: UR7 as the array's address | the other side, when it runs later |

So the threads of the second side write near `0x44778010`. In the program this was found in, compute-sanitizer reports an invalid local
write at `0x4477801c`: that constant plus 12, the array's second element.

**Why it matters:** there is no warning, and the wrong address or value need not crash; it can also give wrong results.

**Workarounds:** `-prec-div=false` or `-use_fast_math` (here; they only move the register allocation), `-Xptxas -O0` (16 times slower),
or inlining the function.

`../../tools/check_uniform.py file.o` looks for the pattern in machine code. It finds this one, and nothing in the project's own build. It
also reports places that are harmless, where a warp's threads always take the same branch, so a finding is a place to look at, no proof.

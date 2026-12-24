#!/bin/bash
# tools/recipe.sh name [seed=1]: the whole training from nothing, in runs/name_1 .. runs/name_5; prints when each stage ended.
#   1  one Gauss-Seidel sweep a substep, the nut's inertia times 40: learns to thread the nut, then to bring it, then to pick
#      it up; goes on until 70% of the nuts that began in the air are threaded (N1 updates at most)
#   2  four sweeps, inertia times 10: nearer to the real physics
#   3  Newton's method, as the original
#   4  the same with less entropy
#   5  the same with four times the worlds
# A stage whose last checkpoint is there already is not run again.
cd "$(dirname "$0")/.."; name=${1:?a name for the run}; seed=${2:-1}; export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
N1=${N1:-5000} N2=${N2:-1000} N3=${N3:-750} N4=${N4:-500} N5=${N5:-400}
C="--give_up 25 --wind 4.5 --gravity 9.81 --focus 16 --std_min 0.1 --std_max 10 --seed $seed"
B="--bank data/reset_bank.bin --bridge data/train_bank.bin --critic_lr 1e-3"
last() { ls runs/$1/*.ckpt 2> /dev/null | tail -1; }
t0=$(date +%s%N); lap() { local ms=$((($(date +%s%N) - t0) / 1000000)); printf "%-34s %5d.%d s\n" "$1" $((ms / 1000)) $((ms % 1000 / 100)); }
stage() { # number, what it is, options...
	local d=${name}_$1 what=$2; shift 2
	if [ -e runs/$d/done ]; then echo "$what: there already"; return; fi
	tools/run.sh $d $C "$@" && touch runs/$d/done || { echo "$what failed: runs/$d/stdout.txt"; exit 1; }
	lap "$what"
}
[ -e data/train_bank.bin ] || build/bridge data/reset_bank.bin data/train_bank.bin > /dev/null || exit 1; lap "demonstrations"
stage 1 "1 sweep" --bank data/train_bank.bin --entropy 6e-3 --sweeps 1 --worlds 16384 --iterations $N1 --save_every 500 --until 0.7
stage 2 "4 sweeps, lighter nut" $B --entropy 6e-3 --sweeps 4 --nut_inertia 10 --worlds 16384 --iterations $N2 --save_every $N2 --checkpoint $(last ${name}_1)
stage 3 "Newton" $B --entropy 6e-3 --sweeps 0 --worlds 16384 --iterations $N3 --save_every 250 --checkpoint $(last ${name}_2)
stage 4 "Newton, less entropy" $B --entropy 1e-3 --sweeps 0 --worlds 16384 --iterations $N4 --save_every 250 --checkpoint $(last ${name}_3)
stage 5 "Newton, 65,536 worlds" $B --entropy 1e-3 --sweeps 0 --worlds 65536 --iterations $N5 --save_every 100 --checkpoint $(last ${name}_4)

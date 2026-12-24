#!/bin/bash
# tools/run.sh name options...: a training run in runs/name, with its own copy of the program
cd "$(dirname "$0")/.."; d=runs/$1; shift; mkdir -p $d; cp build/train $d/train
exec $d/train --steps 8 --log_every 50 --uniform 0 --warm_up 1 "$@" --out $d > $d/stdout.txt 2>&1

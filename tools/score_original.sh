#!/bin/bash
# tools/score_original.sh runs/x/N.ckpt [episodes=512] [seed=1] [noise=0]: a checkpoint's success in the UNMODIFIED source environment.
# Prints the RESULT line; the log is in runs/eval. Needs an installed UW Lab (https://github.com/UW-Lab/UWLab):
#   UWLAB_ROOT  its folder
#   PYTHON      its environment's python; without it, the active environment's
# GPU: CUDA_VISIBLE_DEVICES.
set -e
cd "$(dirname "$0")/.."; root=$PWD; python=${PYTHON:-python}
[ -f "$1" ] || { echo "no checkpoint '$1'" >&2; exit 1; }
[ -d "$UWLAB_ROOT/source/uwlab_tasks" ] || { echo "UWLAB_ROOT must name the folder of UW Lab (https://github.com/UW-Lab/UWLab)" >&2; exit 1; }
export UWLAB_ROOT=$(cd "$UWLAB_ROOT" && pwd)
name=$(basename "$(dirname "$1")")_$(basename "$1" .ckpt); log=$root/runs/eval/$name.source_seed${3:-1}_${4:-0}.log; mkdir -p runs/eval
"$python" tools/export_policy.py "$1" "runs/eval/$name.npz" --clip 10 --raw "runs/eval/$name.net" > /dev/null
cd "$UWLAB_ROOT"
"$python" "$root/reference/evaluate_policy.py" "$root/runs/eval/$name.npz" --envs ${2:-512} --seed ${3:-1} --noise ${4:-0} < /dev/null > "$log" 2>&1 ||
	{ tail -20 "$log" >&2; echo "failed; all of it: $log" >&2; exit 1; }
grep RESULT "$log" | sed 's/.*"iteration"/"iteration"/'

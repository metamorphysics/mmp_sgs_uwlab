#!/bin/bash
# The port against recorded episodes of a policy in the source (reference/record_policy.py): single steps, then whole
# episodes.   tools/transfer.sh episodes(.npz, .bin) policy.net
set -e
cd "$(dirname "$0")/.."
build/replay $1.bin $1.step.bin
build/replay $1.bin $1.played.bin $2
python3 tools/compare_replay_groups.py $1.npz $1.step.bin
python3 tools/compare_replay_turn.py $1.npz $1.step.bin | grep -v "source turns"
python3 tools/compare_played.py $1.npz $1.played.bin

#!/bin/bash
# order: D for all seeds (development), then B, then C2
cd /home/claude/v3
W0=/home/claude/v3/models/aifnet_v4.pt; W1=/home/claude/runs/multi/seed1/aifnet_v4.pt; W2=/home/claude/runs/multi/seed2/aifnet_v4.pt
for set in D B C2; do
  for s in 0 1 2; do
    W=W$s
    python3 experiments/features_v12.py $s ${!W} /home/claude/runs/v12/manifest_v12.json /home/claude/data/v12_dev /home/claude/runs/v12 $set || exit 1
  done
done
echo ALL_DONE

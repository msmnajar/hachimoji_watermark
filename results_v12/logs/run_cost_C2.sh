#!/bin/bash
cd /home/claude/v3
export V12_SCREEN=0
for s in 0 1 2; do
  until [ -f /home/claude/runs/v12/feat_seed${s}_C2.npz ]; do sleep 30; done
  python3 experiments/costs_run_v12.py $s C2 /home/claude/runs/v12 >> /home/claude/runs/v12/logs_cost_C2.txt 2>&1 || exit 1
done
echo C2_COSTS_DONE

#!/bin/bash
cd /home/claude/v3
python3 experiments/costs_run_v12.py 0 D /home/claude/runs/v12 > /home/claude/runs/v12/logs_cost_D0.txt 2>&1 &
python3 experiments/costs_run_v12.py 1 D /home/claude/runs/v12 > /home/claude/runs/v12/logs_cost_D1.txt 2>&1 &
wait
python3 experiments/costs_run_v12.py 2 D /home/claude/runs/v12 > /home/claude/runs/v12/logs_cost_D2.txt 2>&1
echo D_COSTS_DONE

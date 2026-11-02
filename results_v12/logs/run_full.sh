#!/bin/bash
cd /home/claude/v3
python3 experiments/fullcheck_v12.py 0 C2 1185 /home/claude/runs/v12 > /home/claude/runs/v12/logs_full_0.txt 2>&1 &
python3 experiments/fullcheck_v12.py 1 C2 1185 /home/claude/runs/v12 > /home/claude/runs/v12/logs_full_1.txt 2>&1 &
wait
python3 experiments/fullcheck_v12.py 2 C2 1185 /home/claude/runs/v12 > /home/claude/runs/v12/logs_full_2.txt 2>&1
echo FULL_DONE

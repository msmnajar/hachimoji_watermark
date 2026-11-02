#!/bin/bash
cd /home/claude/v3
until grep -q FULL_DONE /tmp/claude-0/-home-claude/c33c2281-95d7-5cdc-aadf-2e775db81265/tasks/b0w5uz1s8.output 2>/dev/null; do sleep 30; done
python3 experiments/conformance_v12.py 0 1185 /home/claude/runs/v12 > /home/claude/runs/v12/logs_conf_0.txt 2>&1 &
python3 experiments/conformance_v12.py 1 1185 /home/claude/runs/v12 > /home/claude/runs/v12/logs_conf_1.txt 2>&1 &
wait
python3 experiments/conformance_v12.py 2 1185 /home/claude/runs/v12 > /home/claude/runs/v12/logs_conf_2.txt 2>&1
echo CONF_DONE

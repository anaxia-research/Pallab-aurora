#!/bin/bash
cd /home/user/pallab-aurora
while pgrep -f "run_deltascf_mixed.py (AURORA|PBE|SCAN) pyridine pyrimidine" > /dev/null; do sleep 20; done
python3 scripts/run_deltascf.py AURORA pyridine --sites C4 --threads 2 > results/run_AURORA_cvtz_check.log 2>&1 &
python3 scripts/run_deltascf_mixed.py SCAN pyridine --sites N1 --grid 5 --tag SCAN_grid5 --threads 2 > results/mixed_SCAN_grid5.log 2>&1 &
wait

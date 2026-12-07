#!/bin/bash
cd ~/DepthStudio
for be in dp2-l dp2-h; do for ds in nyu kitti; do for fm in est gt; do uv run python scripts_bench.py $ds $be $fm > results/log_${ds}_${be}_${fm}.txt 2>&1; done; done; done
echo done > results/big_done.flag

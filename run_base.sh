#!/bin/bash
cd ~/DepthStudio
for ds in nyu kitti; do
 for be in dav2-s dav2-b; do uv run python scripts_bench.py $ds $be est > results/log_${ds}_${be}_est.txt 2>&1; done
 for fm in est gt; do uv run python scripts_bench.py $ds dp1 $fm > results/log_${ds}_dp1_${fm}.txt 2>&1; done
done
echo done > results/base_done.flag

#!/bin/bash
cd ~/DepthStudio
for be in dp2-s dp2-b dp2-b-mlx; do for fm in est gt; do uv run python scripts_bench.py kitti $be $fm > results/log_kitti_${be}_${fm}.txt 2>&1; done; done
echo done > results/kitti_done.flag

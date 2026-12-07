#!/bin/bash
cd ~/DepthStudio
while [ ! -f results/base_done.flag ]; do sleep 5; done
for ds in nyu kitti; do for fm in est gt; do uv run python scripts_bench.py $ds unidepth $fm > results/log_${ds}_unidepth_${fm}.txt 2>&1; done; done
for c in torch-mps-fp32 torch-mps-fp16 torch-mps-bf16 torch-cpu-fp32 mlx-fp32 mlx-fp16 mlx-bf16 coreml-cpu_gpu coreml-cpu_ne coreml-all; do uv run python scripts_backend_exp.py $c > results/log_exp2_$c.txt 2>&1; done
echo done > results/exp2_done.flag
uv run python scripts_exp3_res.py > results/log_exp3.txt 2>&1
uv run python scripts_exp5_temporal.py > results/log_exp5.txt 2>&1
uv run python scripts_exp6_conditions.py > results/log_exp6.txt 2>&1
echo done > results/phase2_done.flag

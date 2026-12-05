#!/bin/bash -l

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export PYTHONPATH=$ROOT:$PYTHONPATH

CONFIG=$ROOT/accelerate_configs/1_gpus_deepspeed_zero2.yaml
SCRIPT=$ROOT/vla_e2e.py
PORT=8914

cd ${ROOT}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate showo
accelerate launch \
  --config_file $CONFIG \
  --main_process_port=$PORT \
  $SCRIPT \
  --server_output=$2

cd -
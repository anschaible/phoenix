#!/bin/bash
# Trains the Phoenix surrogate on a GPU machine.
#
#   scripts/train_surrogate.sh DATA.h5 OUT_DIR [more arguments for phoenix.surrogate.train]
#
# DATA.h5 comes from `python -m phoenix.surrogate.data` (CPU + Agama; copy it over if it was
# made elsewhere). autocvd (pip install autocvd) waits for a free GPU and selects it. The run
# keeps going when the shell is closed and logs to OUT_DIR/train.log. With --install (set
# here) the best network is copied into phoenix/surrogate/weights/ at the end, which makes it
# the default PhoenixMapper(); commit those two files to use it elsewhere.
set -euo pipefail
DATA=${1:?usage: train_surrogate.sh DATA.h5 OUT_DIR [args]}
OUT=${2:?usage: train_surrogate.sh DATA.h5 OUT_DIR [args]}
shift 2

mkdir -p "$OUT"
eval "$(autocvd -n 1 -e)"                  # exports CUDA_VISIBLE_DEVICES of a free GPU
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # allocate GPU memory on demand
echo "$(date): training on GPU $CUDA_VISIBLE_DEVICES" | tee "$OUT/train.log"

nohup python -m phoenix.surrogate.train --data "$DATA" --out "$OUT" --gpus 0 --install "$@" \
    >> "$OUT/train.log" 2>&1 &
echo "Training in the background (PID $!); follow it with: tail -f $OUT/train.log"

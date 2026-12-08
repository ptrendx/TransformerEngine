#!/usr/bin/env bash
# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

SCRIPT_NAME="${SCRIPT_NAME:-test.py}"
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_enable_command_buffer=''"

# Keep each worker inside the set of GPUs that the caller made visible.
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t devices < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
fi
num_processes="${NUM_PROCESSES:-${#devices[@]}}"
if (( num_processes == 0 || num_processes > ${#devices[@]} )); then
    echo "Skipping distributed test: need $num_processes GPUs, found ${#devices[@]}"
    exit 0
fi

pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
for ((rank=0; rank<num_processes; rank++)); do
    CUDA_VISIBLE_DEVICES="${devices[rank]}" python "$SCRIPT_NAME" \
        127.0.0.1:12345 "$rank" "$num_processes" "$@" &
    pids+=("$!")
done

# Propagate failures from any rank to the QA launcher.
for ((rank=0; rank<num_processes; rank++)); do
    wait -n || exit 1
done
trap - EXIT

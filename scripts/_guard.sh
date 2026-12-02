#!/bin/bash
RAM_RESERVE_GB=${RAM_RESERVE_GB:-24}

mem_avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
best_gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | tr -d ' ' | tr ',' ' '; }
gpu_free_mb() { best_gpu | awk '{print $2}'; }
gpu_choice() { echo "GPU ${CUDA_VISIBLE_DEVICES:-?}"; }

wait_resources() {
  local gpu=$1 ram=$2 b idx free
  while true; do
    read idx free <<< "$(best_gpu)"
    if [ "$free" -ge "$gpu" ] && [ "$(mem_avail_gb)" -ge $((ram + RAM_RESERVE_GB)) ]; then
      sleep $((20 + RANDOM % 40))
      read idx free <<< "$(best_gpu)"
      if [ "$free" -ge "$gpu" ] && [ "$(mem_avail_gb)" -ge $((ram + RAM_RESERVE_GB)) ]; then
        export CUDA_VISIBLE_DEVICES=$idx
        return 0
      fi
    fi
    sleep $((60 + RANDOM % 60))
  done
}

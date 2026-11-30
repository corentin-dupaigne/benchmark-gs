#!/usr/bin/env bash
# Run a command while sampling total GPU memory (WSL2 cannot report per-process VRAM).
# Usage: run_with_vram.sh <log_prefix> <command...>
# Writes <log_prefix>.vram.csv (timestamp,used_MiB) and <log_prefix>.summary.txt.
set -u
prefix=$1; shift
baseline=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$prefix.vram.csv" &
mon=$!
start=$(date +%s)
"$@"
rc=$?
end=$(date +%s)
kill $mon 2>/dev/null
peak=$(cut -d, -f2 "$prefix.vram.csv" | sort -n | tail -1)
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
{
  echo "exit_code=$rc"
  echo "wall_time_s=$((end - start))"
  echo "vram_baseline_MiB=$baseline"
  echo "vram_peak_total_MiB=$peak"
  echo "vram_peak_minus_baseline_MiB=$((peak - baseline))"
  echo "vram_total_MiB=$total"
} | tee "$prefix.summary.txt"
exit $rc

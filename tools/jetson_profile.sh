#!/usr/bin/env bash
set -eu

duration_seconds="${1:-30}"
output_file="${2:-jetson_profile_$(date +%Y%m%d_%H%M%S).txt}"

{
  echo "timestamp=$(date --iso-8601=seconds)"
  echo "duration_seconds=${duration_seconds}"
  echo "kernel=$(uname -a)"
  echo "nvpmodel_query"
  sudo nvpmodel -q || true
  sudo nvpmodel -q --verbose || true
  echo "jetson_clocks_query"
  sudo jetson_clocks --show || true
  echo "opencv"
  python3 - <<'PY'
import cv2
print(cv2.__version__)
print("optimized", cv2.useOptimized())
print("cuda_devices", cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, "cuda") else 0)
print(cv2.getBuildInformation())
PY
  echo "tegrastats"
  timeout "${duration_seconds}s" sudo tegrastats --interval 1000 || true
} >"${output_file}" 2>&1

printf '%s\n' "${output_file}"

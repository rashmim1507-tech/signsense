#!/usr/bin/env bash
# Find (and optionally kill) processes still holding AMD GPU memory, e.g. orphaned
# Python/vLLM workers left behind after a crash or Ctrl+C.
#
#   scripts/gpu_cleanup.sh          # list processes using the GPU
#   scripts/gpu_cleanup.sh --kill   # ask before killing each Python/vLLM process
set -uo pipefail

echo "== GPU memory =="
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showmemuse --showpids 2>/dev/null || rocm-smi
elif command -v amd-smi >/dev/null 2>&1; then
  amd-smi process
else
  echo "rocm-smi/amd-smi not found"
fi

echo
echo "== Processes with /dev/kfd open =="
PIDS=$( (fuser /dev/kfd 2>/dev/null || true) | tr -s ' ' '\n' | grep -E '^[0-9]+$' | sort -u)
if [ -z "$PIDS" ]; then
  echo "none"
  exit 0
fi
for pid in $PIDS; do
  printf '%6s  %s\n' "$pid" "$(ps -o args= -p "$pid" 2>/dev/null | cut -c1-120)"
done

if [ "${1:-}" = "--kill" ]; then
  for pid in $PIDS; do
    cmd=$(ps -o args= -p "$pid" 2>/dev/null)
    case "$cmd" in
      *python*|*vllm*|*uvicorn*)
        read -r -p "Kill $pid ($cmd)? [y/N] " ans
        if [ "$ans" = "y" ]; then
          kill "$pid" && sleep 2
          kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
          echo "killed $pid"
        fi
        ;;
    esac
  done
fi

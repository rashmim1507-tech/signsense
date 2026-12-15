#!/usr/bin/env bash
# Start the optional LLM translation server with vLLM on an AMD GPU (ROCm).
# Then set USE_LLM=true in .env. The app falls back to the dictionary if this is down.
#
# --gpu-memory-utilization keeps vLLM from grabbing the whole GPU, so Whisper still fits.
set -euo pipefail

MODEL="${LLM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
PORT="${LLM_PORT:-8001}"
MEM="${VLLM_GPU_MEM:-0.45}"

if command -v vllm >/dev/null 2>&1; then
  exec vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization "$MEM" --max-model-len 2048
fi

# No local vLLM: use AMD's prebuilt ROCm image.
exec docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size 8G \
  -p "$PORT:$PORT" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  rocm/vllm:latest \
  vllm serve "$MODEL" --port "$PORT" --gpu-memory-utilization "$MEM" --max-model-len 2048

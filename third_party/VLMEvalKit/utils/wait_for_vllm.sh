#!/bin/bash
# Wait for vLLM server to be ready

set -eu

VLLM_PID=$1
HEALTH_URL=${2:-"http://localhost:8000/health"}

echo "Waiting for vLLM server..."
while true; do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "vLLM exited unexpectedly"
        exit 1
    fi
    if curl -s -o /dev/null -w '' "${HEALTH_URL}" 2>/dev/null; then
        break
    fi
    sleep 1
done
echo "vLLM server ready."

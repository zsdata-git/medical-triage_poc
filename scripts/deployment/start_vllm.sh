#!/bin/bash
set -e

cd /workspace/medical-triage-poc

export HF_HOME=/workspace/hf_cache

if [ -z "${VLLM_API_KEY:-}" ]; then
    read -rsp "Clé API vLLM : " VLLM_API_KEY
    echo
fi

if [ -z "${VLLM_API_KEY:-}" ]; then
    echo "Erreur : VLLM_API_KEY manquante." >&2
    exit 1
fi

export VLLM_API_KEY

exec /workspace/venv-vllm-legacy/bin/vllm serve \
    unsloth/Qwen3-1.7B-Base-unsloth-bnb-4bit \
    --tokenizer /workspace/models/M2_tokenizer_compat \
    --quantization bitsandbytes \
    --enable-lora \
    --lora-modules medical-triage=/workspace/models/M2 \
    --max-lora-rank 16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.80 \
    --host 127.0.0.1 \
    --port 8003 \
    --api-key "$VLLM_API_KEY"

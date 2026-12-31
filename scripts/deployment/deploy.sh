#!/bin/bash
set -euo pipefail

cd /workspace/medical-triage-poc

mkdir -p logs

echo "Chargement de la configuration..."

set -a
source .env
set +a

: "${VLLM_API_KEY:?VLLM_API_KEY manquante}"
: "${TRIAGE_API_KEY:?TRIAGE_API_KEY manquante}"

echo "Vérification des fichiers nécessaires..."

test -f /workspace/models/M2/adapter_model.safetensors
test -x /workspace/venv-vllm-legacy/bin/vllm
test -x /workspace/venv-api/bin/python

stop_service() {
    local pid_file="$1"

    if [ -f "$pid_file" ]; then
        local pid
        pid=$(cat "$pid_file")

        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid"

            for i in {1..30}; do
                if ! kill -0 "$pid" 2>/dev/null; then
                    break
                fi
                sleep 1
            done

            if kill -0 "$pid" 2>/dev/null; then
                echo "Impossible d'arrêter le processus $pid"
                exit 1
            fi
        fi

        rm -f "$pid_file"
    fi
}

stop_service logs/api.pid
stop_service logs/vllm.pid

if ss -ltn | grep -Eq ':(8000|8003)[[:space:]]'; then
    echo "Erreur : un port nécessaire est déjà occupé."
    exit 1
fi

echo "Démarrage de vLLM..."

nohup bash scripts/deployment/start_vllm.sh \
    > logs/vllm.log 2>&1 < /dev/null &

echo $! > logs/vllm.pid

VLLM_READY=false

for i in {1..120}; do
    if curl --fail --silent \
        -H "Authorization: Bearer $VLLM_API_KEY" \
        http://127.0.0.1:8003/v1/models \
        > /dev/null; then

        VLLM_READY=true
        break
    fi

    if ! kill -0 "$(cat logs/vllm.pid)" 2>/dev/null; then
        echo "Le processus vLLM s'est arrêté."
        exit 1
    fi

    sleep 5
done

if [ "$VLLM_READY" != "true" ]; then
    echo "Échec du démarrage de vLLM."
    exit 1
fi

echo "vLLM opérationnel."

echo "Démarrage de FastAPI..."

nohup bash scripts/deployment/start_api.sh \
    > logs/api.log 2>&1 < /dev/null &

echo $! > logs/api.pid

for i in {1..30}; do
    if curl --fail --silent \
        http://127.0.0.1:8000/health \
        > /dev/null; then

        echo "FastAPI opérationnel."
        echo "Déploiement réussi."
        exit 0
    fi

    sleep 2
done

echo "Échec du démarrage de FastAPI."
exit 1
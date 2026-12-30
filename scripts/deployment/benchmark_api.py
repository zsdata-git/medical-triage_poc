import csv
import json
import os
import time
import statistics
from pathlib import Path
from getpass import getpass

import httpx

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/evaluation/evaluation_cases.jsonl"

if not DATA_PATH.exists():
    DATA_PATH = ROOT / "data/evaluation/evaluation_cases.jsonl"
    
REPORTS_DIR = ROOT / "reports/deployment"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "http://127.0.0.1:8000/triage"

API_KEY = os.getenv("TRIAGE_API_KEY") or getpass("Clé API de triage : ")

with DATA_PATH.open(encoding="utf-8") as f:
    cases = [json.loads(line) for line in f if line.strip()]

results = []

print(f"Nombre de cas : {len(cases)}")
print("Démarrage du benchmark...\n")

benchmark_start = time.perf_counter()

with httpx.Client(timeout=120.0) as client:
    for index, case in enumerate(cases, start=1):

        payload = {
            "instruction": case["instruction"],
            "language": case["language"],
            "follow_up_answers": []
        }

        start = time.perf_counter()

        status_code = None
        predicted = None
        error = None
        success = False

        try:
            response = client.post(
                API_URL,
                json=payload,
                headers={"X-API-Key": API_KEY}
            )

            status_code = response.status_code

            if status_code == 200:
                predicted = response.json()["niveau_urgence"]
                success = True
            else:
                error = f"HTTP_{status_code}"

        except Exception as exc:
            error = type(exc).__name__

        latency = time.perf_counter() - start
        expected = case["expected_urgency"]
        correct = success and predicted == expected

        results.append({
            "id": case["id"],
            "language": case["language"],
            "expected_urgency": expected,
            "predicted_urgency": predicted,
            "status_code": status_code,
            "success": success,
            "correct": correct,
            "latency_seconds": round(latency, 4),
            "error": error
        })

        print(
            f"[{index}/{len(cases)}] "
            f"{case['id']} | "
            f"Attendu : {expected} | "
            f"Prédit : {predicted} | "
            f"{latency:.3f}s | "
            f"{'OK' if correct else 'ECART'}"
        )

duration = time.perf_counter() - benchmark_start

successful = [r for r in results if r["success"]]
latencies = [r["latency_seconds"] for r in successful]

critical = [
    r for r in results
    if r["expected_urgency"] == "maximale"
]

summary = {
    "model_version": "M2",
    "inference_engine": "vLLM",
    "total_requests": len(results),
    "successful_requests": len(successful),
    "failed_requests": len(results) - len(successful),
    "success_rate": len(successful) / len(results),
    "accuracy": sum(r["correct"] for r in results) / len(results),
    "maximal_recall": (
        sum(r["correct"] for r in critical) / len(critical)
        if critical else None
    ),
    "mean_latency_seconds": (
        statistics.mean(latencies) if latencies else None
    ),
    "median_latency_seconds": (
        statistics.median(latencies) if latencies else None
    ),
    "p95_latency_seconds": (
        statistics.quantiles(latencies, n=100, method="inclusive")[94]
        if len(latencies) >= 2 else None
    ),
    "min_latency_seconds": min(latencies) if latencies else None,
    "max_latency_seconds": max(latencies) if latencies else None,
    "total_duration_seconds": duration,
    "throughput_requests_per_second": len(successful) / duration,
    "concurrency": 1
}

with (REPORTS_DIR / "benchmark_results.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

with (REPORTS_DIR / "benchmark_summary.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

print("\n===== RESULTATS DU BENCHMARK =====")
print(json.dumps(summary, indent=4, ensure_ascii=False))
print("\nRapports sauvegardés dans reports/deployment/")

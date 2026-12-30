import csv
import json
import os
import time
import asyncio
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

CONCURRENCY_LEVELS = [1, 4, 8]

with DATA_PATH.open(encoding="utf-8") as f:
    cases = [json.loads(line) for line in f if line.strip()]


async def send_request(client, semaphore, case):
    async with semaphore:
        start = time.perf_counter()

        status_code = None
        predicted = None
        error = None
        success = False

        try:
            response = await client.post(
                API_URL,
                headers={"X-API-Key": API_KEY},
                json={
                    "instruction": case["instruction"],
                    "language": case["language"],
                    "follow_up_answers": []
                }
            )

            status_code = response.status_code

            if status_code == 200:
                predicted = response.json()["niveau_urgence"]
                success = True
            else:
                error = f"HTTP_{status_code}"

        except Exception as exc:
            error = type(exc).__name__

        return {
            "id": case["id"],
            "language": case["language"],
            "expected_urgency": case["expected_urgency"],
            "predicted_urgency": predicted,
            "status_code": status_code,
            "success": success,
            "correct": success and predicted == case["expected_urgency"],
            "latency_seconds": time.perf_counter() - start,
            "error": error
        }


async def benchmark(concurrency):
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=120.0) as client:
        start = time.perf_counter()

        results = await asyncio.gather(*[
            send_request(client, semaphore, case)
            for case in cases
        ])

        duration = time.perf_counter() - start

    for result in results:
        result["concurrency"] = concurrency

    successful = [r for r in results if r["success"]]
    latencies = [r["latency_seconds"] for r in successful]

    critical = [
        r for r in results
        if r["expected_urgency"] == "maximale"
    ]

    summary = {
        "concurrency": concurrency,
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
        "max_latency_seconds": max(latencies) if latencies else None,
        "total_duration_seconds": duration,
        "throughput_requests_per_second": len(successful) / duration
    }

    return results, summary


async def main():
    all_results = []
    summaries = []

    for concurrency in CONCURRENCY_LEVELS:
        print(f"\n===== CONCURRENCE : {concurrency} =====")

        results, summary = await benchmark(concurrency)

        all_results.extend(results)
        summaries.append(summary)

        print(json.dumps(summary, indent=4))

    with (REPORTS_DIR / "load_test_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0]))
        writer.writeheader()
        writer.writerows(all_results)

    with (REPORTS_DIR / "load_test_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nRapports sauvegardés dans reports/deployment/")


if __name__ == "__main__":
    asyncio.run(main())

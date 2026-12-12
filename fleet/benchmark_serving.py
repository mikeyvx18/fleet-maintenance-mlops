import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


BASE_URL = "http://127.0.0.1:8000"
API_KEY = os.getenv("FLEET_API_KEY")

if not API_KEY:
    raise RuntimeError("Set FLEET_API_KEY before running this benchmark.")

HEADERS = {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY,
}

SAMPLE_RECORD = {
    "odometer_km": 176000.0,
    "km_today": 95.0,
    "engine_hours_today": 8.5,
    "idle_min": 45.0,
    "avg_speed_kmh": 42.0,
    "harsh_brake_count": 2,
    "harsh_accel_count": 1,
    "max_engine_temp_c": 98.0,
    "min_oil_pressure_kpa": 210.0,
    "min_battery_v": 12.2,
    "min_tire_pressure_kpa": 230.0,
    "fuel_l_per_100km": 18.5,
    "active_fault_codes": 1,
    "cargo_load_pct": 65.0,
    "ambient_temp_c": 22.0,
    "service_age_days": 75.0,
}

RECORD_COUNT = 100
REPEATS = 5
records = [SAMPLE_RECORD.copy() for _ in range(RECORD_COUNT)]

session = requests.Session()


def check_response(response):
    response.raise_for_status()
    return response.json()



def run_load_test():
    from concurrent.futures import ThreadPoolExecutor

    concurrency_levels = [1, 2, 4, 8, 16]
    total_requests = 160
    latency_budget_ms = 100
    results = []

    check_response(session.post(
        f"{BASE_URL}/predict",
        headers=HEADERS,
        json=SAMPLE_RECORD,
        timeout=30,
    ))

    def worker(count):
        latencies = []
        errors = 0

        with requests.Session() as client:
            for _ in range(count):
                start = time.perf_counter()

                try:
                    response = client.post(
                        f"{BASE_URL}/predict",
                        headers=HEADERS,
                        json=SAMPLE_RECORD,
                        timeout=30,
                    )
                    check_response(response)
                    latencies.append(
                        (time.perf_counter() - start) * 1000
                    )
                except (requests.RequestException, ValueError):
                    errors += 1

        return latencies, errors

    for concurrency in concurrency_levels:
        start = time.perf_counter()

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            outputs = list(pool.map(
                worker,
                [total_requests // concurrency] * concurrency
            ))

        elapsed = time.perf_counter() - start
        latencies = [
            value for timings, _ in outputs for value in timings
        ]
        errors = sum(error for _, error in outputs)

        median = statistics.median(latencies) if latencies else None

        p95 = (
            statistics.quantiles(
                latencies, n=100, method="inclusive"
            )[94]
            if len(latencies) > 1
            else latencies[0] if latencies else None
        )

        result = {
            "concurrent_clients": concurrency,
            "requests": total_requests,
            "successful_requests": len(latencies),
            "failed_requests": errors,
            "median_latency_ms": median,
            "p95_latency_ms": p95,
            "requests_per_second": len(latencies) / elapsed,
            "latency_budget_met": (
                p95 is not None
                and p95 <= latency_budget_ms
                and errors == 0
            ),
        }

        results.append(result)
        print(json.dumps(result, indent=2))

    eligible = [r for r in results if r["latency_budget_met"]]

    capacity = max(
        eligible,
        key=lambda r: r["requests_per_second"],
        default=None,
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "latency_budget_p95_ms": latency_budget_ms,
        "allowed_failed_requests": 0,
        "server_workers_required": 1,
        "measurement": "Local concurrent HTTP requests",
        "results": results,
        "highest_observed_throughput_within_budget": capacity,
        "limitation": "Short local load test, not sustained production capacity.",
    }

    output = (
        Path(__file__).resolve().parents[1]
        / "artifacts"
        / "reports"
        / "load_test_results.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))

    print("\nLOAD TEST COMPLETED")
    print(json.dumps(capacity, indent=2))
    print(f"Saved results to: {output}")


if "--load-test" in __import__("sys").argv:
    run_load_test()
    raise SystemExit(0)


# Warm up both endpoints before measuring.
check_response(
    session.post(
        f"{BASE_URL}/predict",
        headers=HEADERS,
        json=SAMPLE_RECORD,
        timeout=30,
    )
)

check_response(
    session.post(
        f"{BASE_URL}/predict/batch",
        headers=HEADERS,
        json={"records": records},
        timeout=60,
    )
)

single_times = []
batch_times = []

for repeat in range(REPEATS):
    start = time.perf_counter()

    for record in records:
        response = session.post(
            f"{BASE_URL}/predict",
            headers=HEADERS,
            json=record,
            timeout=30,
        )
        check_response(response)

    single_elapsed = time.perf_counter() - start
    single_times.append(single_elapsed)

    start = time.perf_counter()

    response = session.post(
        f"{BASE_URL}/predict/batch",
        headers=HEADERS,
        json={"records": records},
        timeout=60,
    )
    batch_result = check_response(response)

    batch_elapsed = time.perf_counter() - start

    if batch_result["count"] != RECORD_COUNT:
        raise RuntimeError("Batch endpoint returned an unexpected count.")

    batch_times.append(batch_elapsed)

single_median = statistics.median(single_times)
batch_median = statistics.median(batch_times)

results = {
    "benchmark_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "endpoint": BASE_URL,
    "records_per_test": RECORD_COUNT,
    "repetitions": REPEATS,
    "measurement": "End-to-end HTTP client elapsed time, including local API overhead",
    "single_request_mode": {
        "median_total_seconds": single_median,
        "median_seconds_per_record": single_median / RECORD_COUNT,
        "all_repetitions_seconds": single_times,
    },
    "batch_mode": {
        "median_total_seconds": batch_median,
        "median_seconds_per_record": batch_median / RECORD_COUNT,
        "all_repetitions_seconds": batch_times,
    },
    "batch_speedup": (
        single_median / batch_median if batch_median > 0 else None
    ),
}

output_path = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "reports"
    / "serving_latency_comparison.json"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(results, indent=2))

print(json.dumps(results, indent=2))
print(f"\nSaved benchmark results to: {output_path}")

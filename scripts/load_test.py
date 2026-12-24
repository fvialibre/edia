#!/usr/bin/env python3
"""Workshop concurrency rehearsal ("Ensayo General") against EDIA Staging/Production."""

import argparse
import concurrent.futures
import os
import statistics
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _percentile(sorted_vals, pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((pct / 100.0) * (len(sorted_vals) - 1)))
    return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]


def _simulate_http_student(base_url: str, timeout: int) -> tuple[bool, float, str]:
    session = requests.Session()
    t0 = time.monotonic()
    try:
        r1 = session.get(f"{base_url}/", timeout=timeout)
        if r1.status_code != 200:
            return False, time.monotonic() - t0, f"GET / -> {r1.status_code}"

        r2 = session.get(f"{base_url}/config", timeout=timeout)
        if r2.status_code != 200:
            return False, time.monotonic() - t0, f"GET /config -> {r2.status_code}"

        r3 = session.post(
            f"{base_url}/gradio_api/call/apply_workshop_config_on_load",
            json={"data": []},
            timeout=timeout,
        )
        if r3.status_code != 200:
            return False, time.monotonic() - t0, f"POST load -> {r3.status_code}"
        event_id = r3.json().get("event_id")
        if not event_id:
            return False, time.monotonic() - t0, "Missing event_id"

        r4 = session.get(
            f"{base_url}/gradio_api/call/apply_workshop_config_on_load/{event_id}",
            timeout=timeout,
        )
        if r4.status_code != 200 or "event: complete" not in r4.text:
            return False, time.monotonic() - t0, f"GET SSE -> {r4.status_code}"

        return True, time.monotonic() - t0, ""
    except Exception as exc:
        return False, time.monotonic() - t0, str(exc)[:140]
    finally:
        session.close()


def _simulate_llm_ping(api_url: str, token: str, model: str, timeout: int) -> tuple[bool, float, str]:
    t0 = time.monotonic()
    try:
        resp = requests.post(
            api_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Responde solo OK"}],
                "max_tokens": 32,
                "temperature": 0,
            },
            timeout=timeout,
        )
        if resp.status_code != 200:
            return False, time.monotonic() - t0, f"HTTP {resp.status_code}: {resp.text[:100]}"
        return True, time.monotonic() - t0, ""
    except Exception as exc:
        return False, time.monotonic() - t0, str(exc)[:140]


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate concurrent workshop students against EDIA")
    parser.add_argument(
        "--url",
        default="https://staging.edia.kube.ccad.unc.edu.ar",
        help="Target EDIA URL (default: staging)",
    )
    parser.add_argument("--users", type=int, default=50, help="Concurrent simulated students (default: 50)")
    parser.add_argument("--mode", choices=["http", "llm"], default="http", help="http (app load) or llm (LiteLLM burst)")
    parser.add_argument("--timeout", type=int, default=30, help="Per-request timeout in seconds")
    parser.add_argument("--max-error-rate", type=float, default=0.02, help="Fail exit code if error rate exceeds this")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    print(f"[Load Test] mode={args.mode} users={args.users} target={base_url}")

    if args.mode == "llm":
        from modules.config import get_llm_api_url, resolve_chatbot_model
        from modules.secrets import get_secret

        api_url = get_llm_api_url()
        token = get_secret("OLLAMA_API_KEY", "")
        model = resolve_chatbot_model()
        print(f"[Load Test] LiteLLM endpoint={api_url} model={model}")
        fn = lambda _: _simulate_llm_ping(api_url, token, model, args.timeout)
    else:
        fn = lambda _: _simulate_http_student(base_url, args.timeout)

    t_wall = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.users) as ex:
        results = list(ex.map(fn, range(args.users)))
    wall_s = time.monotonic() - t_wall

    latencies = sorted([r[1] for r in results if r[0]])
    failures = [r[2] for r in results if not r[0]]
    ok_count = len(latencies)
    err_rate = len(failures) / max(1, len(results))

    print(f"\n=== Results ({wall_s:.2f}s wall time) ===")
    print(f"  Success:    {ok_count}/{len(results)} ({(1 - err_rate) * 100:.1f}%)")
    if latencies:
        print(f"  p50:        {_percentile(latencies, 50):.2f}s")
        print(f"  p95:        {_percentile(latencies, 95):.2f}s")
        print(f"  p99:        {_percentile(latencies, 99):.2f}s")
        print(f"  mean/max:   {statistics.mean(latencies):.2f}s / {max(latencies):.2f}s")
    if failures:
        print("  Sample errors:")
        for msg in failures[:5]:
            print(f"    - {msg}")

    if err_rate > args.max_error_rate:
        print(f"\nFAIL: error rate {err_rate:.2%} exceeded threshold {args.max_error_rate:.2%}")
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

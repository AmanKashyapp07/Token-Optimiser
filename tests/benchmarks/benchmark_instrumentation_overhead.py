#!/usr/bin/env python3
"""A/B Benchmark: Tracing & Logging Instrumentation Overhead in Token-Optimiser.

Compares three variants under identical async load (after warmup):
  A. Bare (tracing middleware & TraceStore recording skipped, no SQLite write)
  B. In-Memory Tracing (X-Request-ID / perf_counter timing + ExecutionTrace + bounded TraceStore)
  C. In-Memory Tracing + Sync SQLite Persistence (Variant B + Store.record_request per request)

Uses an isolated temporary SQLite database that is deleted automatically on exit.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

import gateway.core.chat as chat_mod
from gateway.core.chat import ChatCompletionRequest, ChatMessage, execute_chat_completion
from gateway.core.store import Store

NUM_REQUESTS = 150
CONCURRENCY = 10
WARMUP_REQUESTS = 20
TRIALS = 3

PROMPTS = [
    "How can I renew a library book?",
    "Where can I find the assignment deadline?",
    "What is the computational complexity of merge sort vs quicksort?",
    "Campus Wi-Fi connect nahi ho raha hai phone me, please help.",
    "Can I get an extension for assignment 2 submission due to medical leave?",
]


def summarize(latencies_ms: list[float], wall_s: float) -> dict[str, Any]:
    s = sorted(latencies_ms)
    n = len(s)

    def pct(p: float) -> float:
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        w = idx - lo
        return round(s[lo] * (1 - w) + s[hi] * w, 3)

    return {
        "count": n,
        "mean_ms": round(statistics.mean(s), 3),
        "p50_ms": pct(50),
        "p95_ms": pct(95),
        "p99_ms": pct(99),
        "max_ms": round(s[-1], 3),
        "rps": round(n / wall_s, 1) if wall_s > 0 else 0.0,
    }


async def run_variant(
    mode: str,
    num_requests: int,
    concurrency: int,
    store: Store | None = None,
) -> tuple[list[float], float]:
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    orig_record = chat_mod._record_trace_in_memory

    if mode == "bare":
        chat_mod._record_trace_in_memory = lambda _tid, _rid, _data: None
    else:
        chat_mod._record_trace_in_memory = orig_record

    class DummyState:
        request_id = "bench-req"

    class DummyRequest:
        state = DummyState()
        headers: dict[str, str] = {}

    class DummyResponse:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

    async def worker(idx: int) -> None:
        text = PROMPTS[idx % len(PROMPTS)]
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content=text)],
            policy="balanced",
            format_constraint="none",
            use_cache=False,
            max_tokens=50,
        )
        dummy_req = DummyRequest()
        dummy_res = DummyResponse()

        async with sem:
            t0 = time.perf_counter()
            if mode in ("in_memory_trace", "trace_plus_sqlite"):
                rid = uuid.uuid4().hex
                dummy_req.state.request_id = rid
            res = await execute_chat_completion(req, dummy_req, dummy_res)
            if mode == "trace_plus_sqlite" and store is not None:
                store.record_request(
                    text=text,
                    language="en",
                    result={
                        "id": res.id,
                        "trace_id": res.trace.trace_id,
                        "cost_usd": res.optimisation.get("cost_usd", 0.0),
                        "prompt_tokens": res.usage.prompt_tokens,
                        "completion_tokens": res.usage.completion_tokens,
                    },
                )
            if mode in ("in_memory_trace", "trace_plus_sqlite"):
                dummy_res.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
            latencies_ms.append((time.perf_counter() - t0) * 1000)

    try:
        t_start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(num_requests)))
        wall_s = time.perf_counter() - t_start
    finally:
        chat_mod._record_trace_in_memory = orig_record

    return latencies_ms, wall_s


async def main() -> None:
    print("========================================================================")
    print("  TOKEN-OPTIMISER INSTRUMENTATION & LOGGING OVERHEAD A/B BENCHMARK")
    print("========================================================================")
    print(f"Workload: {NUM_REQUESTS} reqs x concurrency={CONCURRENCY} | Warmup: {WARMUP_REQUESTS} | Trials: {TRIALS}\n")

    with tempfile.TemporaryDirectory(prefix="token-opt-bench-") as tmp_dir:
        db_path = Path(tmp_dir) / "bench_requests.sqlite3"
        store = Store(db_path)

        # Warmup
        await run_variant("bare", WARMUP_REQUESTS, CONCURRENCY)
        await run_variant("in_memory_trace", WARMUP_REQUESTS, CONCURRENCY)
        await run_variant("trace_plus_sqlite", WARMUP_REQUESTS, CONCURRENCY, store=store)

        results_raw: dict[str, tuple[list[float], float]] = {}
        for mode in ("bare", "in_memory_trace", "trace_plus_sqlite"):
            all_lat: list[float] = []
            total_wall = 0.0
            for _ in range(TRIALS):
                lats, wall = await run_variant(mode, NUM_REQUESTS, CONCURRENCY, store=store)
                all_lat.extend(lats)
                total_wall += wall
            results_raw[mode] = (all_lat, total_wall)

        summary = {k: summarize(v[0], v[1]) for k, v in results_raw.items()}
        base_p50 = summary["bare"]["p50_ms"]
        base_p95 = summary["bare"]["p95_ms"]

        print(f"{'Variant':<30} {'n':>5} {'p50 ms':>9} {'p95 ms':>9} {'p99 ms':>9} {'RPS':>8} {'Δp50':>12} {'Δp95':>12}")
        print("-" * 102)
        labels = {
            "bare": "A. Bare (Tracing/DB OFF)",
            "in_memory_trace": "B. + In-Memory TraceStore",
            "trace_plus_sqlite": "C. + Sync SQLite Persistence",
        }
        for mode in ("bare", "in_memory_trace", "trace_plus_sqlite"):
            s = summary[mode]
            dp50 = s["p50_ms"] - base_p50
            dp50_pct = (dp50 / base_p50 * 100) if base_p50 > 0 else 0.0
            dp95 = s["p95_ms"] - base_p95
            dp95_pct = (dp95 / base_p95 * 100) if base_p95 > 0 else 0.0
            print(
                f"{labels[mode]:<30} {s['count']:>5} {s['p50_ms']:>9.3f} {s['p95_ms']:>9.3f} "
                f"{s['p99_ms']:>9.3f} {s['rps']:>8.1f} {dp50:>+6.2f}ms({dp50_pct:>+4.0f}%) {dp95:>+6.2f}ms({dp95_pct:>+4.0f}%)"
            )

        out_dir = ROOT / "tests" / "benchmarks" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "instrumentation_overhead.json"
        out_file.write_text(
            json.dumps(
                {
                    "workload": {
                        "requests_per_trial": NUM_REQUESTS,
                        "concurrency": CONCURRENCY,
                        "warmup": WARMUP_REQUESTS,
                        "trials": TRIALS,
                    },
                    "variants": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved JSON results to: {out_file}")


if __name__ == "__main__":
    asyncio.run(main())

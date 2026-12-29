#!/usr/bin/env python3
"""Evaluates Semantic Cache on messy, uncurated-style lowercase & Hinglish queries.

Logs per-bucket FPR, precision, recall, 95% Wilson CIs, latency p50, and every
false positive / false negative so fixes are driven by measured failures.

Usage:
    .venv/bin/python tests/benchmarks/evaluate_cache_messy.py --out backend/data/eval/cache_messy_baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_SRC = ROOT_DIR / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from gateway.core.eval_engine import wilson_score_interval
from gateway.features.cache.context_cache import (
    CachedEntryMetadata,
    TwoLayerContextCache,
    hash_system_prompt,
    normalize_query_text,
)
from gateway.modules.m12_semantic.embeddings import SemanticEmbedder

DATASET_FILE = ROOT_DIR / "backend" / "data" / "eval" / "cache_messy_queries.jsonl"


def load_dataset(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def evaluate(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    embedder = SemanticEmbedder(use_st=False)
    tp = fp = tn = fn = 0
    by_cat: dict[str, dict[str, int]] = {}
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for i, item in enumerate(records):
        cat = item["category"]
        by_cat.setdefault(cat, {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "total": 0})
        by_cat[cat]["total"] += 1

        cache = TwoLayerContextCache(embedder=embedder)
        rec = CachedEntryMetadata(
            cache_id=i + 1,
            question=item["query_a"],
            normalized=normalize_query_text(item["query_a"]),
            answer=f"cached answer for {item['query_a']}",
            scope_id=item.get("scope_a", "public"),
            model_id="auto",
            system_prompt_hash=hash_system_prompt(item.get("system_prompt_a")),
            format_constraint=item.get("format_a", "none"),
        )
        cache.insert(rec)

        t0 = time.perf_counter()
        res = cache.lookup(
            query=item["query_b"],
            scope_id=item.get("scope_b", "public"),
            system_prompt=item.get("system_prompt_b"),
            format_constraint=item.get("format_b", "none"),
            threshold_override=threshold,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        predicted = bool(res["hit"])
        expected = bool(item["expected_hit"])
        sim = float(res.get("similarity", 0.0))

        if predicted and expected:
            tp += 1
            by_cat[cat]["tp"] += 1
        elif predicted and not expected:
            fp += 1
            by_cat[cat]["fp"] += 1
            false_positives.append({
                "id": item["id"],
                "category": cat,
                "query_a": item["query_a"],
                "query_b": item["query_b"],
                "similarity": sim,
                "layer": res.get("layer"),
            })
        elif not predicted and not expected:
            tn += 1
            by_cat[cat]["tn"] += 1
        else:
            fn += 1
            by_cat[cat]["fn"] += 1
            false_negatives.append({
                "id": item["id"],
                "category": cat,
                "query_a": item["query_a"],
                "query_b": item["query_b"],
                "similarity": sim,
                "rejection_details": res.get("rejection_details", []),
            })

    total_pos = tp + fn
    total_neg = tn + fp
    prec_pt = tp / (tp + fp) if (tp + fp) else 1.0
    prec_lo, prec_hi = wilson_score_interval(tp, tp + fp) if (tp + fp) else (1.0, 1.0)
    rec_pt = tp / total_pos if total_pos else 0.0
    rec_lo, rec_hi = wilson_score_interval(tp, total_pos) if total_pos else (0.0, 0.0)
    fpr_pt = fp / total_neg if total_neg else 0.0
    fpr_lo, fpr_hi = wilson_score_interval(fp, total_neg) if total_neg else (0.0, 0.0)

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0.0

    categories_out: dict[str, Any] = {}
    for cat, c in by_cat.items():
        c_neg = c["tn"] + c["fp"]
        c_pos = c["tp"] + c["fn"]
        categories_out[cat] = {
            **c,
            "fpr_pct": round((c["fp"] / c_neg) * 100, 2) if c_neg else 0.0,
            "recall_pct": round((c["tp"] / c_pos) * 100, 2) if c_pos else None,
        }

    return {
        "threshold": threshold,
        "sample_size": len(records),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision_pct": round(prec_pt * 100, 2),
        "precision_ci_95": [round(prec_lo, 2), round(prec_hi, 2)],
        "recall_pct": round(rec_pt * 100, 2),
        "recall_ci_95": [round(rec_lo, 2), round(rec_hi, 2)],
        "fpr_pct": round(fpr_pt * 100, 2),
        "fpr_ci_95": [round(fpr_lo, 2), round(fpr_hi, 2)],
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "categories": categories_out,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--show-fp", action="store_true")
    args = parser.parse_args()

    records = load_dataset(args.dataset)
    report = {
        "benchmark_name": "Messy Lowercase & Hinglish Semantic Cache Evaluation",
        "dataset": str(args.dataset.relative_to(ROOT_DIR)),
        "total_pairs": len(records),
        "production_threshold": args.threshold,
        "production_metrics": evaluate(records, args.threshold),
        "threshold_sweep": [evaluate(records, t) for t in (0.40, 0.50, 0.55, 0.60)],
    }

    pm = report["production_metrics"]
    print("=" * 98)
    print(f" MESSY QUERY SEMANTIC CACHE EVAL ({len(records)} pairs, threshold={args.threshold})")
    print("=" * 98)
    print(
        f" TP={pm['tp']}  FP={pm['fp']}  TN={pm['tn']}  FN={pm['fn']} | "
        f"Prec={pm['precision_pct']:.1f}% CI {pm['precision_ci_95']} | "
        f"Recall={pm['recall_pct']:.1f}% CI {pm['recall_ci_95']} | "
        f"FPR={pm['fpr_pct']:.2f}% CI {pm['fpr_ci_95']} | "
        f"p50={pm['latency_p50_ms']:.3f}ms p95={pm['latency_p95_ms']:.3f}ms"
    )
    print("-" * 98)
    print(f"{'Category':<24} | {'Total':>5} | {'TP':>3} | {'FP':>3} | {'TN':>3} | {'FN':>3} | {'FPR%':>6} | {'Recall%':>7}")
    print("-" * 98)
    for cat, c in pm["categories"].items():
        rec_s = f"{c['recall_pct']:>6.1f}%" if c["recall_pct"] is not None else "    n/a"
        print(
            f"{cat:<24} | {c['total']:>5} | {c['tp']:>3} | {c['fp']:>3} | {c['tn']:>3} | {c['fn']:>3} | "
            f"{c['fpr_pct']:>5.1f}% | {rec_s}"
        )

    if args.show_fp and pm["false_positives"]:
        print("-" * 98)
        print(f" FALSE POSITIVES ({len(pm['false_positives'])}):")
        for fp in pm["false_positives"]:
            print(f"  [{fp['category']}] sim={fp['similarity']:.3f} | {fp['query_a']!r}  vs  {fp['query_b']!r}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

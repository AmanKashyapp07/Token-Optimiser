<div align="center">

# Token Optimiser

### Cost-aware, CPU-first LLM inference gateway that cuts spend per *correct* task by 43.5%.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8+-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/Tests-284_Passing-10b981?logo=pytest&logoColor=white)](tests/run_all_tests.py)

[Repository](https://github.com/AmanKashyapp07/Token-Optimiser) · [350-Pair Trap Dataset](backend/data/eval/cache_semantic_traps_400.jsonl) · [Eval Script](tests/benchmarks/evaluate_cache_fpr.py)

</div>

---

## Why Token Optimiser

Most LLM "cost savers" cheat on aggregate metrics: **naive semantic caches** serve confident wrong hits when negation or tenant scope flips, and **fixed token caps** look 47% cheaper on raw spend while silently truncating **28% of answers**. Token Optimiser sits behind the standard OpenAI SDK and optimizes **effective cost per correct task** on CPU (`< 50 MB` RAM, zero GPU needed).

| Headline Result | Measured | Baseline |
| :--- | :--- | :--- |
| **Net Cost per Correct Task** | **$8.37 / 10k** (**-43.5%**, 0% truncation) | $14.80 / 10k (GPT-4o) |
| **Adversarial Cache Safety** | **0 false hits / 350 traps** ($\text{FPR} \le 0.86\%$) | Raw vector cache |
| **L1 / L2 Cache Latency** | **`< 0.15 ms`** / **`1.85 ms`** median | Full LLM round-trip |
| **Hinglish Input Compaction** | **-24.7% input tokens** (KV cache intact) | Raw user prompt |
| **Gateway Overhead & Spike Load** | **5.44 ms** p50 (**`> 1,200 req/s`** coalesced) | 147.8 req/s cold |

---

## Architecture

![01 — CPU-First Inference Gateway Overview](./assets/TokenOptimiser-01-Inference-Gateway-Overview.png)

Drop-in OpenAI-compatible proxy (`base_url="http://localhost:8000/v1"`): stateless FastAPI pods handle intake, caching, compaction, routing, and budgeting while Redis coordinates Singleflight leases, HNSW vectors, and circuit breaker state.

---

## Core Engineering Bets

### 1. 9-Gate Semantic Cache (Zero False Hits on 350 Traps)
Tenant scope and multi-turn history are hard partition/hash keys (`scope_id::model::system_hash::format::query`). In Layer 2, top-$K=5$ vector candidates must pass **9 deterministic compatibility gates** (system prompt, format, model, negation/antonyms including Hinglish `nahi`/`na`/`mat`, language, temporal bucket, IDs, numbers, proper nouns) before reuse. ([Dataset](backend/data/eval/cache_semantic_traps_400.jsonl) · [Script](tests/benchmarks/evaluate_cache_fpr.py) · [Results](backend/data/eval/cache_fpr_benchmark_400.json))

![02 — 9-Gate Semantic Cache & Trap Defense](./assets/TokenOptimiser-02-Semantic-Cache-Trap-Defense.png)

### 2. Complexity Routing + Adaptive Ridge Budgeting
Prompt length is a bad difficulty signal. A 16-feature classifier routes easy queries to economy tiers (`balanced` default caps under-routing at **6.0%**), and a Ridge regressor enforces $\min(300, \max(35, \hat{y} + 1.645\hat{\sigma}))$—adding **7.0% direct savings** over routing alone with **0.0% truncation** (vs. 28% for a naive 40-token cap).

![03 — 16-Feature Complexity Routing & Ridge Budgeting](./assets/TokenOptimiser-03-Complexity-Routing-Ridge-Budgeting.png)

### 3. Hinglish Compaction Without Breaking Prefix Caching
Conversational filler (`bhai`, `suno`, `yaar`, `please urgently`) inflates prompts **24.7%**. Compaction mutates *only* dynamic user turns while leaving static system prompts and few-shot templates untouched—preserving 50%–90% upstream provider KV-cache discounts.

![04 — Hinglish Compaction & KV-Cache Invariant](./assets/TokenOptimiser-04-Hinglish-Compaction-KV-Cache.png)

---

## Honest Trade-Offs (v1 → v2)

- **Deterministic negation & NER rules trade recall for CPU speed:** Static antonym maps and capitalization-based entity checks avoid GPU/model latency, but filler phrasing or inconsistent casing can trigger false misses.
- **Exact multi-turn prefix hashing:** Hashing `sha256(turns[:-1]) :: last_turn` eliminates history leaks at the cost of zero semantic reuse when earlier turns are slightly rephrased.
- **Not for creative writing or $T > 0$:** Fixed budgets clip open-ended prose, and caching is intentionally disabled under stochastic sampling.

---

## Run It in 60 Seconds

```bash
docker compose up --build   # Gateway (:8000) + Studio (:8080)
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-tenant-api-key")
res = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "How do I renew my library book online?"}],
    extra_body={"format_constraint": "3 bullets", "use_cache": True},
)
```

```bash
npm run test:all   # 284 passing tests (52 frontend + 232 backend) + Ruff + tsc
```

<details>
<summary><strong>Full Benchmark Tables, Competitive Matrix & Verification</strong></summary>

#### Cost per Correct Task (250-task benchmark: HumanEval, GSM8K, IndicQA, HotpotQA, JSON)

| Pipeline | Cost / 10k | Truncation | Correctness | Effective / 10k Correct | Net vs GPT-4o |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unconstrained (GPT-4o)** | $13.85 | 0.0% | 93.6% | **$14.80** | Baseline |
| **Static 40-token Cap** | $5.64 | 28.0% | 72.0% | **$7.83** | +47.1% (broken outputs) |
| **1.5× Input Length Rule** | $5.70 | 30.4% | 65.4% | **$8.71** | +41.1% (clipped answers) |
| **Routing Only (No Cap)** | $7.77 | 0.0% | 86.4% | **$8.99** | +39.3% |
| **Token Optimiser (Route + ML Cap)** | **$7.23** | **0.0%** | **86.4%** | **$8.37** | **+43.5%** |
| **L1 / L2 Cache Hit** | $0.01 / $0.02 | 0.0% | 100.0%* | **$0.01 / $0.02** | **+99.9% / +99.8%** |

#### Expected Monthly Savings by Hit Rate

| Hit Rate | Blended / 10k | 1M req/mo | 10M req/mo | Workload |
| :---: | :---: | :---: | :---: | :--- |
| **10%** | $12.47 | **$138.22** | **$1,382.20** | Cold / long-tail |
| **25%** | $10.39 | **$345.85** | **$3,458.50** | Standard SaaS |
| **40%** | $8.31 | **$553.48** | **$5,534.80** | Internal docs / FAQ |

#### Competitive Positioning

| Capability | Token Optimiser | LiteLLM | Portkey | GPTCache | Native Provider |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Semantic Cache Safety** | **9-Gate** | Exact (opt-in) | Exact (opt-in) | Raw vector | Exact prefix |
| **Entity / Negation Gates** | **Yes** | No | No | No | N/A |
| **Output Budgeting** | **ML Ridge** | Static cap | Static cap | None | None |
| **Indic/Hinglish Compaction** | **Yes** | No | No | No | No |
| **Runtime Footprint** | **< 50 MB + Redis** | Python proxy | Cloud / SaaS | Local vec DB | Provider |

#### Verification Suite

| Suite | Result | Duration |
| :--- | :---: | :---: |
| Frontend `tsc` + Vitest + Vite build | PASS | 6.09s |
| Backend Ruff + Pytest (all 4 features) | PASS | 8.48s |

</details>

---

<div align="center">

Built by **Aman Kashyap** · [GitHub](https://github.com/AmanKashyapp07) · [Report an Issue](https://github.com/AmanKashyapp07/Token-Optimiser/issues)

</div>

<div align="center">

<sub><b>ENGINEERING SHOWCASE &nbsp;·&nbsp; ISSUE 02 &nbsp;·&nbsp; v1.0.0 &nbsp;·&nbsp; DEC 2026</b></sub>

# Token Optimiser

### *Spend less per right answer, without touching your OpenAI SDK.*

A CPU-first LLM inference gateway built for real English and Hinglish traffic. It combines a 9-gate semantic cache, complexity-based routing, adaptive output budgets, and prefix-safe compaction behind a drop-in proxy.

<br/>

[![Python](https://img.shields.io/badge/Python-3.11+-111827?style=flat-square&logo=python&logoColor=3776AB)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-111827?style=flat-square&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-111827?style=flat-square&logo=typescript&logoColor=3178C6)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-111827?style=flat-square&logo=react&logoColor=61DAFB)](https://react.dev/)
[![Redis](https://img.shields.io/badge/Redis-7-111827?style=flat-square&logo=redis&logoColor=DC382D)](https://redis.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-111827?style=flat-square&logo=docker&logoColor=2496ED)](docker-compose.yml)
[![License](https://img.shields.io/badge/License-MIT-111827?style=flat-square)](LICENSE)

[**Release `v1.0.0`**](https://github.com/AmanKashyapp07/Token-Optimiser/releases/tag/v1.0.0) &nbsp;·&nbsp; [**Security Policy**](SECURITY.md) &nbsp;·&nbsp; [**Contributing**](CONTRIBUTING.md) &nbsp;·&nbsp; [**Run Locally ↓**](#run-it-in-60-seconds)

</div>

---

## By the Numbers

| **-43.5%** | **0 / 350** | **1.85 ms** | **-24.7%** | **> 1,200/s** |
| :---: | :---: | :---: | :---: | :---: |
| Lower cost per *correct* task *(`$8.37` vs `$14.80` / 10k)* | False hits on adversarial traps *(95% CI upper `1.09%`)* | Median semantic cache hit *(exact `< 0.15 ms`)* | Hinglish input token cut *(prefix KV cache intact)* | Spike load throughput *(coalesced vs `143.0/s` cold)* |

> *Measured locally on Apple M4, CPU-only (`< 50 MB` RAM, zero GPU), **Dec 29, 2026**, against the repository evaluation suites. Full workloads and boundaries are listed below.*

---

## The Problem

> *"A cheap wrong answer costs more than the token you saved."*

Most LLM cost savers game headline bills in **three predictable ways**:

1. **Naive semantic caches serve confident lies:** cosine similarity alone happily reuses an answer after negation, numbers, entities, or tenant scope flip.
2. **Fixed token caps silently wreck quality:** a flat 40-token cap looks 47% cheaper on raw spend while truncating **28% of answers**.
3. **Global prompt rewriting breaks provider caches:** stripping static system prompts ruins the 50% to 90% upstream KV-cache discount, and Indic/Hinglish prompts pay a steep extra tokenizer tax.

**Token Optimiser sits behind the standard OpenAI base URL and optimizes effective cost per correct task, keeping deterministic safety gates in front of every dollar saved.**

---

## Four Engineering Bets

### 01 &nbsp;·&nbsp; 9-Gate Semantic Cache *(Zero False Hits on 350 Traps)*
Tenant scope and multi-turn conversation history form hard partition keys so answers never bleed across users or earlier turns. Exact hits return in **`< 0.15 ms`**.

On semantic lookup, the top five vector candidates must pass **9 deterministic compatibility gates** (system prompt, output format, model, negation and contractions including Hinglish, language, temporal bucket, IDs, numbers, and location/entity slots) before reuse.

- **Curated 430-pair suite (`0.55`):** `0 / 350` false hits (Wilson 95% CI upper **`1.09%`**), **`100%` precision**, **`50.0%` recall** (up from `25.0%` after fixing substring and fake-ID bugs).
- **Messy lowercase & Hinglish suite (`200` pairs, `140` traps):** before hardening, **`96 / 140` (`68.6%` FPR)** leaked through (e.g., `"jobs in pune"` vs `"jobs in mumbai"`, `"can't"` vs `"can"`, `"mumbai se pune"` vs `"pune se mumbai"`). After adding lowercase relational slots, symmetric entity checks, travel-scoped route ordering, word-boundary temporals, and negation contractions: **`0 / 140` (`0.0%` FPR**, Wilson CI upper **`2.67%`**), **`80.0%` recall** (up from `78.3%`), **`0.041 ms` p50** (`+0.006 ms`).
- **Residual limit on unseen noun swaps:** non-slot lowercase nouns (e.g., `"best pizza in pune"` vs `"best burger in pune"`) can still collide at lexical similarity `0.61`, which is where a lightweight cross-encoder earns its cost.

---

### 02 &nbsp;·&nbsp; Complexity Routing & Adaptive Output Budgets
Prompt length is a poor proxy for difficulty. A 16-feature classifier sends routine queries to economy models while keeping under-routing capped at **`6.0%`** under the default balanced policy.

On top of routing, a Ridge regressor predicts an output cap plus an upper confidence margin clamped between `35` and `300` tokens. That adds **`7.0%` direct savings** over routing alone while holding truncation at **`0.0%`** (versus `28.0%` for a static 40-token cap and `30.4%` for a 1.5× input-length rule).

---

### 03 &nbsp;·&nbsp; Hinglish Compaction Without Breaking Prefix Caching
Conversational filler inflates Hinglish prompts by **`24.7%`**, and Devanagari carries up to a **`66%` to `397%` tokenizer tax** across modern GPT tokenizers compared with equivalent English.

Compaction strips filler **only from dynamic user turns**, leaving static system prompts and few-shot templates byte-identical. Upstream provider KV-cache hits stay intact while dynamic token counts drop.

---

### 04 &nbsp;·&nbsp; Request Coalescing & CPU-First Resilience
Stateless FastAPI workers coordinate Redis-backed singleflight leases and circuit breakers so identical traffic spikes collapse into one upstream call: **`> 1,200 req/s`** coalesced versus **`143.0 req/s`** cold (`30` requests at concurrency `5`), with **`5.25 ms` p50** (`17.45 ms` p95) gateway overhead.

An included A/B tracing benchmark confirms that adding in-memory tracing plus sync SQLite persistence stays lightweight: **`4.48 ms` bare → `4.48 ms` traced → `4.77 ms` traced + SQLite** median (`+0.29 ms` / `+6%`, `450` requests at concurrency `10`, `208.9 req/s`).

---

## Transparency: Where v1 Stops

Clear scope beats inflated claims. Here is exactly what Token Optimiser v1 does and where v2 hardening begins.

| Area | Current v1 Reality | Path to Multi-Tenant Production |
| :--- | :--- | :--- |
| **Rule-based cache gates** | Lowercase slots, contractions, and routes catch `140 / 140` messy traps (`50%` recall curated, `80%` messy); non-slot lowercase noun swaps (e.g., `"pizza"` vs `"burger"`) remain a lexical blind spot | Lightweight cross-encoder on borderline misses + real-traffic shadow log |
| **Multi-turn hashing** | Exact prefix hashing prevents history leaks, so rephrased earlier turns never hit cache | Canonical turn summarization with versioned history keys |
| **Sampling & creative tasks** | Fixed budgets clip open-ended prose; caching stays disabled when temperature is above zero | Opt-out policies by task class and streaming-aware budgets |
| **Auth & rate limiting** | Plain key comparison with a dev key-prefix fallback; in-memory limiter with test-header override; unauthenticated local Redis | Hashed key store, constant-time checks, Redis-backed limiter & ACL auth |

*(Read the full breakdown in [SECURITY.md](SECURITY.md).)*

---

## Run It in 60 Seconds

```bash
docker compose up --build   # Gateway (:8000) + Studio (:8080) + Redis (:6379)
```

Point any OpenAI-compatible client at `http://localhost:8000/v1` with model set to `auto`.

```bash
npm run test:all        # Frontend tsc + Vitest + Vite build, backend Ruff + Pytest
npm run benchmark:all   # Re-runs the full local benchmark suite
```

---

<details>
<summary><strong>Full Benchmark Tables, Competitive Matrix & Stack</strong></summary>

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, scikit-learn, `sklearn-crfsuite`, `tiktoken`, Redis |
| **Frontend** | React 19, TypeScript 5.8, Tailwind CSS v4, Recharts, Vite |
| **Runtime** | Docker Compose, SQLite runtime store, Redis 7 (optional semantic & compression extras) |
| **Verification** | Pytest (`287` passing) + Ruff, Vitest + `tsc` (`frontend`), `1,080` JSONL evaluation cases (`430` curated + `200` messy + `450` suite/routing) |

#### Cost per Correct Task *(250-task suite: HumanEval, GSM8K, IndicQA, HotpotQA, JSON)*

| Pipeline | Cost / 10k | Truncation | Correctness | Effective / 10k Correct | Net vs GPT-4o |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unconstrained (GPT-4o)** | `$13.85` | `0.0%` | `93.6%` | **`$14.80`** | Baseline |
| **Static 40-token Cap** | `$5.64` | `28.0%` | `72.0%` | **`$7.83`** | `+47.1%` *(broken outputs)* |
| **1.5× Input Length Rule** | `$5.70` | `30.4%` | `65.4%` | **`$8.71`** | `+41.1%` *(clipped answers)* |
| **Routing Only (No Cap)** | `$7.77` | `0.0%` | `86.4%` | **`$8.99`** | `+39.3%` |
| **Token Optimiser (Route + ML Cap)** | **`$7.23`** | **`0.0%`** | **`86.4%`** | **`$8.37`** | **`+43.5%`** |
| **L1 / L2 Cache Hit** | `$0.01 / $0.02` | `0.0%` | `100.0%*` | **`$0.01 / $0.02`** | **`+99.9% / +99.8%`** |

#### Indic & Hinglish Tokenizer Tax *(15-triple parallel benchmark)*

| Tokenizer | English Avg | Hinglish Avg *(tax)* | Devanagari Avg *(tax)* |
| :--- | :---: | :---: | :---: |
| **`o200k_base` (GPT-4o)** | `13.07` | `14.60` (`+11.7%`) | `21.73` (`+66.3%`) |
| **`cl100k_base` (GPT-4 / 3.5)** | `13.20` | `15.53` (`+17.7%`) | `65.53` (`+396.5%`) |
| **`p50k_base` (GPT-3 / Codex)** | `13.60` | `17.13` (`+26.0%`) | `106.93` (`+686.3%`) |

#### Expected Monthly Savings by Cache Hit Rate

| Hit Rate | Blended / 10k | 1M req/mo | 10M req/mo | Workload |
| :---: | :---: | :---: | :---: | :--- |
| **10%** | `$12.47` | **`$138.22`** | **`$1,382.20`** | Cold / long-tail |
| **25%** | `$10.39` | **`$345.85`** | **`$3,458.50`** | Standard SaaS |
| **40%** | `$8.31` | **`$553.48`** | **`$5,534.80`** | Internal docs / FAQ |

#### Competitive Positioning

| Capability | Token Optimiser | LiteLLM | Portkey | GPTCache | Native Provider |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Semantic Cache Safety** | **9-Gate** | Exact *(opt-in)* | Exact *(opt-in)* | Raw vector | Exact prefix |
| **Entity / Negation Gates** | **Yes** | No | No | No | N/A |
| **Output Budgeting** | **ML Ridge** | Static cap | Static cap | None | None |
| **Indic/Hinglish Compaction** | **Yes** | No | No | No | No |
| **Runtime Footprint** | **`< 50 MB` + Redis** | Python proxy | Cloud / SaaS | Local vec DB | Provider |

</details>

---

<div align="center">

**Built by Aman Kashyap** &nbsp;·&nbsp; B.Tech IT, IIIT Allahabad &nbsp;·&nbsp; [GitHub](https://github.com/AmanKashyapp07) &nbsp;·&nbsp; [Contributing](CONTRIBUTING.md)

</div>

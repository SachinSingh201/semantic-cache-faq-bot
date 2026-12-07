# Semantic Cache for an E-Commerce FAQ Bot (`ZonMart`)

> **Cache hit rate 46.0% on 100 test questions at threshold 0.85 with 0 false hits; LLM calls down 46.0%; average latency down from 6724.9 ms to 3641.9 ms (cache hits in 10.39 ms).**

A production-oriented semantic vector cache in Python for bilingual (English + Romanized Hinglish) e-commerce support queries. Instead of invoking an LLM for every rephrased repeat question, incoming queries are encoded into L2-normalized 384-d embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), matched via FAISS (`IndexFlatIP`), and protected by **asymmetric negation**, **near-miss topic**, **PII/order-ID**, and **TTL** guards before returning a cached reply.

---

## Features

- **Bilingual Semantic Matching:** Supports English and Romanized Hinglish customer queries (`"refund kab milega?"` / `"After return pickup, how many days for refund?"`).
- **Four Safety & Correctness Guards ([`src/guards.py`](./src/guards.py)):**
  1. **PII / Order-ID Bypass:** Queries containing order IDs (`ORD-98421`), emails, phones, or account/UTR numbers skip shared cache reads/writes to prevent cross-user data leaks and route to live order lookup.
  2. **Asymmetric Negation Guard:** Blocks opposite-intent hits across English and Hinglish (`not`, `no`, `never`, `can't`, `nahi`, `mat`, `na`).
  3. **Near-Miss Topic Guard:** Prevents cross-topic collisions on similar phrasing (e.g., `"How do I cancel my order?"` vs. `"How do I cancel my membership?"`, or delivery time vs. refund time).
  4. **TTL Hygiene:** Automatically expires stale policy entries after `CACHE_TTL_DAYS` (default `7`).
- **Multi-Provider LLM & Fallback ([`src/llm_client.py`](./src/llm_client.py)):** Configured for **Google Gemini (`gemini-2.5-flash`)** by default, with pluggable support for local **Ollama**, **OpenAI**, **Anthropic**, and a KB-grounded deterministic fallback.
- **Interactive Web Console & Cache Inspector ([`src/web/`](./src/web/)):** Clean FastAPI + HTML/CSS/JS interface starting from an empty (`0`-entry) cache so you can watch first-time LLM misses become instant semantic hits, inspect/delete individual FAISS entries, and review benchmark sweeps.
- **Security Hardening ([`src/web/security.py`](./src/web/security.py)):** Salted PBKDF2-SHA256 password hashing, HTTP-only HMAC-signed session cookies, protected `/admin` telemetry, sliding-window rate limiting (`429`), strict CSP (`script-src 'self'`), `textContent`-only DOM rendering, and parameterized SQLite queries.

---

## Architecture & Project Workflow

```mermaid
flowchart LR
    Q[Customer Question] --> PII_IN{Order ID / PII?}
    PII_IN -- Yes --> ORD[Live Order Lookup / LLM]
    PII_IN -- No --> EMB[Embed + L2 Normalize]
    EMB --> FAISS[FAISS IndexFlatIP Top-1]
    FAISS --> THR{Sim >= 0.85?}
    THR -- No --> LLM[Call LLM + KB Context]
    THR -- Yes --> GRD{TTL, Negation & Topic OK?}
    GRD -- Fail --> LLM
    GRD -- Pass --> HIT[Cache HIT: ~10 ms, 0 tokens]
    LLM --> PII_OUT{Answer Safe?}
    PII_OUT -- Yes --> SAVE[Save in FAISS + JSON]
    PII_OUT -- No --> RET[Return without Caching]
    SAVE --> RET
    ORD --> RET
```

### Request Workflow
1. **Preprocess & PII Check:** Strip control characters and detect order IDs (`ORD-*`), emails, or phone numbers. User-specific requests bypass shared cache read/write.
2. **Embed & Search:** Encode the query into a normalized 384-d vector and run top-1 cosine similarity search in FAISS `IndexFlatIP`.
3. **Guard Validation:** Verify similarity $\ge$ threshold (`0.85`), valid TTL, matching negation polarity, and no topic conflict.
4. **LLM Fallback & Dynamic Warmup:** On a cache miss, retrieve matching store policy context ([`data/kb_policies.json`](./data/kb_policies.json) / [`data/faqs.json`](./data/faqs.json)), call the LLM framed to the customer's preference (`concise`, `detailed`, or `hinglish`), and store safe answers in FAISS.

---

## Project Structure

```text
semantic-cache-faq-bot/
├── .github/workflows/ci.yml      # Automated pytest CI check
├── .env.example                  # Sample environment configuration
├── .gitignore                    # Excludes .env, .venv, *.db, logs, caches
├── PROJECT_EXPLANATION.md        # Beginner-friendly walkthrough & interview prep
├── README.md
├── requirements.txt
├── data/
│   ├── demo_orders.json          # Synthetic demo order statuses (ORD-98421, etc.)
│   ├── faqs.json                 # 30 canonical EN/Hinglish support FAQs
│   ├── kb_policies.json          # 28 ZonMart policy topics for KB-grounded misses
│   └── test_questions.json       # 100 labelled evaluation queries (60 pos / 40 neg)
├── results/
│   ├── threshold_sweep.json      # Saved 0.75 -> 0.95 sweep & ablation metrics
│   └── threshold_sweep.md        # Markdown benchmark summary
├── src/
│   ├── bot.py                    # Core SemanticCacheBot pipeline & JSONL logger
│   ├── cache_store.py            # FAISS IndexFlatIP + pickle-free JSON persistence
│   ├── config.py                 # Typed Pydantic settings
│   ├── demo.py                   # 7-scenario CLI demonstration
│   ├── embedder.py               # sentence-transformers wrapper
│   ├── guards.py                 # Negation, topic, PII, and TTL guards
│   ├── llm_client.py             # Gemini / Ollama / OpenAI / Anthropic / fallback
│   ├── sweep.py                  # Threshold sweep & negation ablation runner
│   └── web/
│       ├── app.py                # Hardened FastAPI server & API routes
│       ├── security.py           # PBKDF2, signed sessions, rate limiter, CSP
│       ├── static/               # CSS, SVG favicon, vanilla JS (textContent only)
│       └── templates/            # Editorial Jinja2 views (light/dark theme)
└── tests/
    ├── test_semantic_cache.py    # Core cache, guard, & dataset tests
    └── test_web_security.py      # Auth, RBAC, rate-limit, CORS, header, & 404 tests
```

---

## Benchmark & Ablation Results (100 Labelled Questions)

- **Seed Corpus:** 30 canonical FAQs ([`data/faqs.json`](./data/faqs.json))
- **Test Set:** 100 labelled queries ([`data/test_questions.json`](./data/test_questions.json)): `60` English & Hinglish paraphrases + `40` negative queries (`10` negation traps, `5` PII queries, `25` out-of-scope queries)
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`10.37 ms` avg embed latency)
- **Baseline LLM:** `ollama:qwen3:8b` (`6,724.9 ms` avg uncached latency)

| Threshold | Hits / 100 | True Hits | False Hits (Guarded) | False Hits (No Negation Guard) | In-Scope Recall (of 60) | Avg Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.75` | 54 | 53 | 1 | 7 | 88.3% | 3103.9 |
| `0.80` | 48 | 47 | 1 | 6 | 78.3% | 3507.4 |
| **`0.85`** | **46** | **46** | **0** | **5** | **76.7%** | **3641.9** |
| `0.90` | 36 | 36 | 0 | 3 | 60.0% | 4314.4 |
| `0.95` | 22 | 22 | 0 | 0 | 36.7% | 5255.8 |

### Real Negation Traps Caught at `0.85`
- `"Refund nahi milega after return pickup?"` matched `faq_01` at cosine `0.8728` &rarr; **Blocked** (`negation_mismatch`)
- `"Do not cancel my order before it is shipped"` matched `faq_03` at cosine `0.9302` &rarr; **Blocked** (`negation_mismatch`)
- `"Do not combine two separate orders into one shipment"` matched `faq_14` at cosine `0.9188` &rarr; **Blocked** (`negation_mismatch`)

---

## Web Interface & CLI Previews

### Web Console Views (`http://127.0.0.1:8001`)
| View | Purpose |
| :--- | :--- |
| `#home` | Plain-language overview, 4-step workflow, and implemented guard strategies |
| `#console` | Interactive chatbot with empty (`0`-entry) initial cache, threshold/preference controls, and live telemetry |
| `#architecture` | Request lifecycle SVG diagram and preprocessing/guard breakdown |
| `#benchmarks` | Visual bar charts and full `0.75 → 0.95` sweep + ablation table |
| `#inspector` | Live FAISS entry inspector with per-entry delete and clear-all controls |
| `/login` &amp; `/admin` | PBKDF2-authenticated customer/admin sign-in and protected SQLite query telemetry |

### Scripted 7-Scenario Demo Output (`python -m src.demo`)
| Scenario | Query | Status | Similarity | Latency (ms) | Tokens | Guard |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Cold start | `How long does it take to receive a refund after return pickup?` | `MISS` | `0.0000` | `6516.49` | `141` | `-` |
| 2. Paraphrase #1 | `After return pickup, how many days to receive a refund?` | **`HIT`** | `0.9665` | **`38.98`** | **`0`** | `-` |
| 3. Paraphrase #2 | `How long to get a refund once the return is picked up?` | **`HIT`** | `0.9038` | **`33.33`** | **`0`** | `-` |
| 4. Hinglish cold miss | `refund kab milega after return pickup?` | `MISS` | `0.7956` | `6578.35` | `133` | `-` |
| 5. Hinglish repeat | `return pickup ke baad refund kab milega?` | **`HIT`** | `0.9129` | **`36.46`** | **`0`** | `-` |
| 6. Negation trap | `refund nahi milega after return pickup?` | `MISS` | `0.9023` | `10033.01` | `148` | `negation_mismatch` |
| 7. PII query | `Check refund for my order ORD-98421` | `MISS` | `0.0000` | `6576.06` | `136` | `pii_detected(order_id)` |

---

## Setup & Usage

```bash
# 1. Clone the repository
git clone https://github.com/SachinSingh201/semantic-cache-faq-bot.git
cd semantic-cache-faq-bot

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure environment variables (optional Gemini key; runs offline fallback without one)
cp .env.example .env
```

### Run Tests, CLI Benchmarks, & Web App

```bash
# Run all 12 unit & web security tests
pytest -v

# Launch the Web Console (http://127.0.0.1:8001)
uvicorn src.web.app:create_app --factory --host 127.0.0.1 --port 8001

# Run the CLI 7-scenario demo
python -m src.demo --fallback

# Re-run the 100-question threshold sweep (requires configured LLM)
python -m src.sweep
```

> For a deep dive into every module and interview Q&amp;A talking points, see [`PROJECT_EXPLANATION.md`](./PROJECT_EXPLANATION.md).

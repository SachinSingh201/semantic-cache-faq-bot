# Project 1 Explained: Semantic Cache for an E-Commerce FAQ Bot

> **One-line summary:** Instead of paying an LLM to answer the same customer question written in 10 different ways, this project remembers past answers by **meaning** (using vector similarity), adds safety checks so opposite or private questions never get wrong answers, and cuts LLM calls by **46%** with **0 false hits**.

---

## 1. What Is This Project About? (In Simple Language)

Imagine you run an online shopping store. Every day, hundreds of customers ask your support bot:
- *"How long does it take to get a refund after pickup?"*
- *"After return pickup, how many days to receive a refund?"*
- *"Return pickup ke baad refund kab milega?"*

All three questions mean the **exact same thing** and have the **exact same policy answer** (*3 to 5 business days; 24–48 hours for UPI*).

### Why normal caching fails
A traditional cache (like a Python dictionary or standard key-value Redis lookup) only matches **exact text**:
- `"refund kab milega?"` $\neq$ `"refund kab tak milega?"`
- Even one extra word or a spelling variation causes a **cache miss**, forcing the bot to call the LLM again (~6.7 seconds locally on `qwen3:8b`, or extra API cost on OpenAI/Gemini).

### How Semantic Caching solves it
A **semantic cache** converts each question into a list of numbers (an **embedding vector**) that captures its *meaning*.
- Questions with similar meanings sit close together in vector space.
- When a new question arrives, we check if a *meaningfully similar* question is already in the cache.
- **If yes (Cache Hit):** We return the saved answer in **~10–39 milliseconds** using **0 LLM tokens**.
- **If no (Cache Miss):** We call the LLM once, verify the answer has no private user data, and save it for future users.

---

## 2. Tech Stack: What Each Tool Does and Why We Used It

| Technology | Role in This Project | Why We Chose It (Easy Explanation) |
| :--- | :--- | :--- |
| **Python 3.10+ & `uv`** | Core language & virtual environment manager | Clean ecosystem for AI/ML; `uv` creates `.venv` and installs dependencies cleanly and reproducibly. |
| **`sentence-transformers`** (`paraphrase-multilingual-MiniLM-L12-v2`) | Turns text into **384-dimensional normalized vectors** | Runs locally on CPU (~10 ms/query). Choosing the *multilingual* model instead of English-only lets the bot handle Indian e-commerce queries in both English and Hinglish. |
| **FAISS** (`faiss-cpu`, `IndexFlatIP`) | Vector similarity search engine | Meta's fast C++ vector library. Because vectors are L2-normalized (length = 1), `IndexFlatIP` (inner product) directly computes **cosine similarity** in sub-millisecond time without needing Docker or a separate database server. |
| **Custom Guards** (`src/guards.py`) | **Negation**, **PII**, and **TTL** safety checks | Embeddings alone can't tell `"refund milega?"` apart from `"refund nahi milega"`. Rule-based guards prevent wrong answers, privacy leaks, and stale policy info. |
| **Ollama (`qwen3:8b`) + `httpx`** | Local LLM for cache misses (plus OpenAI/Anthropic/Gemini support) | Lets the whole project run 100% free and privately on your laptop while keeping a single `.env` switch to swap in cloud LLM APIs. |
| **`pydantic` & `pydantic-settings`** | Config validation | Reads `.env` safely and catches invalid settings (like a similarity threshold outside `0.0–1.0`) before the app runs. |
| **JSON & JSONL** | Safe storage & request logging | Stores FAISS metadata in UTF-8 JSON (avoiding unsafe `pickle` deserialization) and logs every query's hit/miss, latency, and tokens to `logs/requests.jsonl`. |
| **`rich` & `pytest`** | Terminal tables & automated tests | `rich` prints clean benchmark tables; `pytest` verifies guards, FAISS persistence, and bot behavior in seconds. |

---

## 3. How the Complete System Works (Step-by-Step)

When a user sends a question to `SemanticCacheBot.ask()` in [`src/bot.py`](./src/bot.py), it goes through **6 steps**:

```text
User Question
   │
   ▼
[1] PII Guard ──(Has Order ID / Email / Phone?)──► Skip Shared Cache ──► Call LLM Directly
   │ (Safe, generic question)
   ▼
[2] Embedder converts question into 384-d unit vector (~10 ms)
   │
   ▼
[3] FAISS IndexFlatIP finds the single closest cached question
   │
   ▼
[4] Threshold Check: Is cosine similarity >= 0.85?
   │ (No) ────────────────────────────────────────► Cache MISS ──► Call LLM ──► Save if safe
   │ (Yes)
   ▼
[5] Safety Guards:
     • TTL Guard: Is cached entry younger than 7 days?
     • Negation Guard: Do both questions agree on negation (no/not/nahi/mat)?
   │ (Failed) ────────────────────────────────────► Cache MISS ──► Call LLM
   │ (Passed)
   ▼
[6] Cache HIT! Return saved answer (~10-39 ms, 0 LLM tokens) + Log to JSONL
```

---

## 4. Concrete Walkthrough Examples (From Real Project Runs)

These examples come directly from running [`src/demo.py`](./src/demo.py) and [`src/sweep.py`](./src/sweep.py) on this codebase with `paraphrase-multilingual-MiniLM-L12-v2` and local Ollama `qwen3:8b`:

### Example 1: Cold Start → Two Paraphrase Hits (Happy Path)
1. **User 1 asks:** `"How long does it take to receive a refund after return pickup?"`
   - Cache is empty → **MISS** → Calls `qwen3:8b` (**`6,516.49 ms`**, `141` tokens).
   - Answer is generic policy text (no PII), so it gets saved in FAISS.
2. **User 2 asks:** `"After return pickup, how many days to receive a refund?"`
   - Similarity = **`0.9665`** ($\ge 0.85$), TTL OK, no negation mismatch → **HIT** in **`38.98 ms`** (`0` tokens).
3. **User 3 asks:** `"How long to get a refund once the return is picked up?"`
   - Similarity = **`0.9038`** ($\ge 0.85$) → **HIT** in **`33.33 ms`** (`0` tokens).

**Takeaway:** User 2 and User 3 got the answer **~170x–195x faster** than calling the LLM, at **zero token cost**.

---

### Example 2: Hinglish Cross-Script Behavior (Important Real-World Lesson!)
4. **User 4 asks (Hinglish):** `"refund kab milega after return pickup?"`
   - Against the English-only cached question, similarity was **`0.7956`** (`< 0.85`).
   - Why? Because `paraphrase-multilingual-MiniLM-L12-v2` was trained mostly on *native scripts* (like Devanagari Hindi), not Romanized Hinglish (`kab`, `milega`).
   - So it honestly registered a **MISS** (`6,578.35 ms`, `133` tokens) — **and cached that Hinglish phrasing**.
5. **User 5 asks (Hinglish variation):** `"return pickup ke baad refund kab milega?"`
   - Now it compares against User 4's cached Hinglish entry → Similarity = **`0.9129`** → **HIT** in **`36.46 ms`** (`0` tokens)!

**Takeaway:** Even when cross-script similarity is lower initially, caching first-time Hinglish misses dynamically makes all future Hinglish variations hit fast.

---

### Example 3: The Negation Trap (Why Threshold Alone Is Dangerous)
6. **User 6 asks:** `"refund nahi milega after return pickup?"`
   - Look at the cosine similarity against `"refund kab milega after return pickup?"`: **`0.9023`**!
   - A naive semantic cache with threshold `0.85` would say `0.9023 >= 0.85` → **WRONG CACHE HIT**, telling an anxious user *"Refunds are processed in 3–5 days"* when they asked why they might *not* get a refund!
   - **Our Negation Guard** checks `extract_negation_tokens()` on both strings:
     - User query has `['nahi']`
     - Cached question has `[]` (no negation)
     - Asymmetric negation detected → **Guard blocks the hit** (`negation_mismatch`) and routes safely to the LLM.

**Real examples caught in our 100-question benchmark at threshold `0.85`:**
- `"Do not cancel my order before it is shipped"` matched `"Can I cancel my order before it is shipped?"` at **`0.9302`** → **Blocked!**
- `"Do not combine two separate orders into one shipment"` matched `"Can I combine two separate orders into one shipment?"` at **`0.9188`** → **Blocked!**
- `"Please do not change my delivery address after placing an order"` matched `"Can I change my delivery address after placing an order?"` at **`0.9113`** → **Blocked!**

---

### Example 4: PII / User-Specific Guard (Preventing Cross-User Data Leaks)
7. **User 7 asks:** `"Check refund for my order ORD-98421"`
   - Imagine if Customer A's order status (`"Order ORD-98421 for Priya was refunded Rs 1,299"`) got cached, and Customer B asked `"Check refund for my order ORD-77100"` and got Customer A's answer because both questions are 95% similar!
   - **Our PII Guard** scans incoming queries (and outgoing LLM answers before caching) for order IDs (`ORD-\d+`), emails, Indian mobile numbers, 10–16 digit account/card numbers, `"my name is ..."`, and UTR IDs.
   - Here it triggered `pii_detected(order_id)`, bypassed reading from the shared cache, called the LLM, and set `cached_after_miss = False`.

---

## 5. File-by-File Map of Project 1

- [`data/faqs.json`](./data/faqs.json) — 30 canonical e-commerce support FAQs (20 English + 10 Hinglish).
- [`data/test_questions.json`](./data/test_questions.json) — 100 labelled evaluation queries (60 paraphrases, 10 negation traps, 5 PII queries, 25 out-of-scope questions).
- [`src/config.py`](./src/config.py) — Loads `.env` settings safely using Pydantic (`SIMILARITY_THRESHOLD=0.85`, `CACHE_TTL_DAYS=7`).
- [`src/embedder.py`](./src/embedder.py) — Wraps `SentenceTransformer` with `normalize_embeddings=True`.
- [`src/guards.py`](./src/guards.py) — Contains `check_negation_guard`, `check_pii_guard`, and `check_ttl_guard`.
- [`src/cache_store.py`](./src/cache_store.py) — `FaissSemanticCache` using `IndexFlatIP` + JSON metadata sidecar (no `pickle`).
- [`src/llm_client.py`](./src/llm_client.py) — Calls Ollama (`qwen3:8b`), OpenAI, Anthropic, Gemini, or offline test fallback.
- [`src/bot.py`](./src/bot.py) — Orchestrates the full lookup → guard → LLM → store → JSONL logging flow.
- [`src/sweep.py`](./src/sweep.py) — Sweeps thresholds `0.75` to `0.95` and runs the negation-guard ablation study.
- [`src/demo.py`](./src/demo.py) — Live 7-scenario terminal demo.
- [`tests/test_semantic_cache.py`](./tests/test_semantic_cache.py) — 6 automated pytest tests (all passing).
- [`results/threshold_sweep.md`](./results/threshold_sweep.md) — Saved benchmark report from our actual run.

---

## 6. Understanding the Benchmark Numbers

We tested 5 thresholds (`0.75, 0.80, 0.85, 0.90, 0.95`) across all 100 labelled questions:

| Threshold | Hit Rate | True Hits | False Hits (With Guard) | False Hits (Without Guard) | Avg Latency |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.75` | 54.0% | 53 | 1 | 7 | 3103.9 ms |
| `0.80` | 48.0% | 47 | 1 | 6 | 3507.4 ms |
| **`0.85`** | **46.0%** | **46** | **0** | **5** | **3641.9 ms** |
| `0.90` | 36.0% | 36 | 0 | 3 | 4314.4 ms |
| `0.95` | 22.0% | 22 | 0 | 0 | 5255.8 ms |

**How to read this:**
- Lower threshold (`0.75`) = more hits (54%), **but** starts returning wrong answers (`1` false hit even with guards; `7` without).
- Higher threshold (`0.95`) = super safe (`0` false hits), **but** misses 38 out of 60 paraphrases (only 22% hit rate).
- **`0.85` is the sweet spot:** **0 false hits**, **46.0% overall hit rate** (**76.7% recall** on the 60 in-scope paraphrases), **46.0% fewer LLM calls**, and average end-to-end latency drops from **`6,724.9 ms`** to **`3,641.9 ms`** (with cache hits serving in **`10.39 ms`**).

---

## 7. How to Explain This Project in an Interview

### 30-Second Elevator Pitch
> "I built a semantic cache for an English + Hinglish e-commerce FAQ bot using `paraphrase-multilingual-MiniLM-L12-v2` and FAISS (`IndexFlatIP`), backed by local Ollama (`qwen3:8b`). Instead of matching exact strings, it matches query meaning. I benchmarked thresholds from `0.75` to `0.95` on 100 labelled queries and added three production guards—an asymmetric negation guard, a PII/order-ID bypass guard, and TTL expiration. At threshold `0.85`, it cut LLM calls by **46%** with **0 false hits** and dropped cache-hit latency from **6.7 seconds** to **~10 milliseconds**."

### Top Interview Questions & Strong Answers

**Q1: Why use semantic caching instead of normal exact-match caching (like Redis key-value)?**  
> "In customer support, users rarely type the exact same string twice—someone asks `'Can I cancel my order before it ships?'` and another asks `'Is it possible to cancel an order prior to shipping?'`. Exact-match caching misses both. Semantic caching embeds queries into L2-normalized vectors so paraphrases hit in ~10 ms."

**Q2: What is the biggest risk of semantic caching, and how did you handle it?**  
> "False hits—especially **negation flips**. Bi-encoder embeddings focus heavily on shared topic words like `cancel` and `order`, so `'Do not cancel my order before it is shipped'` scored `0.9302` cosine similarity against `'Can I cancel my order before it is shipped?'`. I added an asymmetric negation guard across English and Hinglish cues (`not`, `no`, `never`, `nahi`, `mat`, etc.): if one query has negation and the cached one doesn't, we skip the cache. In my ablation test at `0.85`, that single guard reduced false hits from **5 down to 0**."

**Q3: How did you choose `0.85` instead of guessing a number?**  
> "I built a 100-question labelled test set—60 positive paraphrases and 40 negatives (out-of-scope, negation traps, and PII queries)—and swept thresholds from `0.75` to `0.95` in `0.05` steps. At `0.75` and `0.80` we still had 1 non-negation false hit, while `0.90` lost 10 true hits (`36` vs `46`). `0.85` gave the highest hit rate (`46%`, or `76.7%` of in-scope questions) with **0 false hits**."

**Q4: Why did you add a PII guard and TTL to a cache?**  
> "Two reasons: **security** and **freshness**. First, if a user asks `'Check refund for order ORD-98421'`, caching that response globally risks leaking one customer's order data to another customer whose query looks semantically similar. So my PII guard blocks caching whenever order IDs, emails, phones, or account numbers appear. Second, prices and return policies change over time, so every entry has a 7-day TTL."

**Q5: What did you learn about multilingual embeddings on Hinglish?**  
> "I noticed in my sweep that `paraphrase-multilingual-MiniLM-L12-v2` scores Romanized Hinglish (`'refund kab milega?'`) lower against pure English anchors because it's trained primarily on native scripts like Devanagari. Once a Hinglish query misses once and gets cached, follow-up Hinglish variations like `'return pickup ke baad refund kab milega?'` match at `0.9129` and hit in `36 ms`."

**Q6: How would you take this from a local FAISS prototype to production scale?**  
> "Three changes:
> 1. Swap single-process FAISS for **Redis + RedisVL `SemanticCache`** so multiple API workers share one distributed cache with native TTL eviction.
> 2. Partition cache namespaces by **`tenant_id` / `user_tier`** (shared public FAQ namespace + isolated per-user/account scope).
> 3. Optionally add a fast cross-encoder reranker or LLM verifier for borderline similarity scores (say `0.80–0.85`) if recall needs to be pushed higher without risking false hits."

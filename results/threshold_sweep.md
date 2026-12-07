# Threshold Sweep Report

- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **LLM backend benchmarked:** `ollama:qwen3:8b`
- **Uncached baseline average latency:** `6724.9 ms`
- **Recommended threshold:** `0.85` (Hit rate `46.0%`, `0` false hits, avg latency `3641.9 ms`, cache-hit latency `10.39 ms`)

## Guarded Sweep (Negation Guard + PII Guard Enabled)

| Threshold | Hits / 100 | True Hits | False Hits | Hit Rate | In-Scope Recall (of 60) | Avg Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.75 | 54 | 53 | 1 | 54.0% | 88.3% | 3103.9 |
| 0.80 | 48 | 47 | 1 | 48.0% | 78.3% | 3507.4 |
| 0.85 | 46 | 46 | 0 | 46.0% | 76.7% | 3641.9 |
| 0.90 | 36 | 36 | 0 | 36.0% | 60.0% | 4314.4 |
| 0.95 | 22 | 22 | 0 | 22.0% | 36.7% | 5255.8 |

## Ablation: Without Negation Guard

| Threshold | Hits / 100 | True Hits | False Hits |
| :---: | :---: | :---: | :---: |
| 0.75 | 60 | 53 | 7 |
| 0.80 | 53 | 47 | 6 |
| 0.85 | 51 | 46 | 5 |
| 0.90 | 39 | 36 | 3 |
| 0.95 | 22 | 22 | 0 |

## Examples Caught by Negation Guard at Threshold 0.85

- **q_061**: `Refund nahi milega after return pickup?` matched `faq_01` (`Refund kab milega after return pickup?`) at cosine `0.8728` -> **blocked** (negation_mismatch(query=['nahi'], cached=[]))
- **q_062**: `Do not cancel my order before it is shipped` matched `faq_03` (`Can I cancel my order before it is shipped?`) at cosine `0.9302` -> **blocked** (negation_mismatch(query=['not'], cached=[]))
- **q_063**: `Do not delete my shopping account and personal data` matched `faq_24` (`How can I delete my shopping account and personal data?`) at cosine `0.8938` -> **blocked** (negation_mismatch(query=['not'], cached=[]))
- **q_064**: `Please do not change my delivery address after placing an order` matched `faq_13` (`Can I change my delivery address after placing an order?`) at cosine `0.9113` -> **blocked** (negation_mismatch(query=['not'], cached=[]))
- **q_067**: `Do not combine two separate orders into one shipment` matched `faq_14` (`Can I combine two separate orders into one shipment?`) at cosine `0.9188` -> **blocked** (negation_mismatch(query=['not'], cached=[]))

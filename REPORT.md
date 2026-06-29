# rwkv-6-7b — RWKV-6-7B (pure linear-attention RNN)

`RWKV-6-7B (pure linear-attention RNN)` at **Q4 (4.8 GB)**. Placement: **single 5090**. **Decode ~143.0 tok/s, 7/7 clean.** RWKV-6 'Finch' — pure RNN/linear-attention, NO softmax attention, 7B.

## Decode throughput (7 workloads, single 5090)
| Workload | decode tok/s |
|---|---|
| JSON / structured | 145.4 |
| Translation (multilingual) | 145.1 |
| Summarization | 144.7 |
| Free-form prose | 144.2 |
| Math / reasoning | 142.2 |
| Code generation | 141.3 |
| Chat / dialogue | 137.9 |
| **Average** | **~143.0** (prefill ~500) |

## Serving configuration
| Param | Value |
|---|---|
| Backend | llama.cpp build-master |
| Quant | Q4, 4.8 GB |
| Placement | single RTX 5090, full residency |
| Flags | `-ngl 99 -fa on --cache-type-k/v q8_0 --no-mmap --jinja -c 8192` |

## Analysis — architecture
**Pure RNN / linear attention (RWKV-6 'Finch') — NO softmax attention at all**, and it LOADS on llama.cpp. The dead-flat decode curve (138-145) is the RNN signature: **constant-time per token, zero KV-cache growth** (state is a fixed-size recurrent vector, not a growing cache). Radically different from transformers — and it serves cleanly at 143.0 tok/s.

## Verdict
✅ **Works, 7/7 clean, ~143.0 tok/s.** Diverse-architecture exploration — extends the map to RWKV-6 'Finch' — pure RNN/linear-attention.

_2026-06-29 · single-5090 · llama.cpp · architecture exploration (HF-auth unlocked)._

# serve-rwkv-6-7b — how to serve **RWKV-6-7B (pure linear-attention RNN)** efficiently (any GPU)

*A GPU-agnostic operations manual for one model. The reference tok/s is from one rig; the **recipe applies to any GPU**
— figure out your VRAM, then follow it.*

- **Architecture:** RWKV-6 'Finch' — pure RNN/linear attention, NO softmax attention, 7B
- **Fits in VRAM?** YES — Q4 ≈4.8 GB fits any ≥8 GB card

## Recipe
**Single card, full residency** + `--jinja`. **Pure RNN / linear attention — NO softmax attention at all**, and it loads on llama.cpp. State is a fixed-size recurrent vector → ZERO KV-cache growth → constant memory regardless of context length. Dead-flat decode curve is the RNN signature.

**Serving flags (llama.cpp):**
```
-ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --no-mmap --jinja   # single card
```

## Reference throughput
~143 tok/s, dead-flat across workloads (138-145) — constant-time RNN decode, no KV growth.

## Failures → fixes
- A completely different paradigm; some tooling assumes a KV cache (RWKV has none).

## Verdict
Proof that pure-RNN (RWKV) serves on llama.cpp; zero-KV-growth = constant memory for any context.

---
## The one decision: does it FIT in your VRAM?
Estimate size ≈ params × bytes/weight (Q4≈0.5, Q8≈1, FP16≈2 B/param) + KV + ~2–3 GB overhead.
- **Fits** → full GPU residency, **no offload**, single card if it fits on one → *bandwidth-bound, fast.*
- **Doesn't fit** → offload experts to RAM (use `-fit on`), keep the active path on GPU → *RAM-bandwidth-bound, slower.*

## Measure honestly
Use the server's **`/completion` decode timings** (`predicted_per_second`), greedy, cache off, multiple workloads —
NOT short OpenAI wall-time (it understates decode). See `bench_decode.py`.

## Files
- `REPORT.md` — the detailed benchmark (throughput · config · tuning-research+sources · analysis · failures), if present.
- `bench_decode.py` — honest decode-tok/s measurement (`/completion` timings).
- `launcher-entry.json` — a ready-to-paste config (name + serving flags) for whatever model server you run.

*Part of a per-model serving-playbook set.*

# Phase 1A — Model layer: how it works

## Files

| File | Role |
|---|---|
| `models/args.py` | `ModelArgs`/`RopeArgs` from a `config.json` dict; rejects unsupported features |
| `models/rope.py` | `compute_inv_freq` (default, llama3), `rope_cos_sin`, `apply_rope` |
| `attention/base.py` | `AttentionMetadata` (flattened-batch layout) and the `AttentionBackend` protocol |
| `attention/dense.py` | `DenseCausalBackend`: per-sequence causal SDPA, no cache |
| `models/llama_like.py` | `RMSNorm`, `Attention` (GQA), `MLP` (SwiGLU), `DecoderLayer`, `LlamaLikeModel` |
| `models/loader.py` | `resolve_model_dir` (pinned revision), strict safetensors loading |
| `models/registry.py` | `LlamaForCausalLM`, `Qwen2ForCausalLM` → `LlamaLikeModel` |

## RoPE and the llama3 scaling

RoPE encodes position by **rotating** pairs of query/key dimensions by an angle proportional to
the position. Pair `i` rotates at frequency `inv_freq[i] = theta^(-2i/d)`: early pairs spin fast
(fine position), late pairs slowly (coarse position). Because both q and k are rotated, the dot
product `q_m · k_n` depends only on the *relative* offset `m - n`.

- **Layout:** Hugging Face checkpoints use "rotate half": dimension `j` pairs with `j + d/2`, so
  `rotate_half(x) = [-x2, x1]` and `x' = x·cos + rotate_half(x)·sin`. Using interleaved pairs
  instead would silently scramble positions, which is why RoPE is tested against transformers.
- **llama3 scaling** (Llama 3.1+) stretches context from 8k to 128k without retraining from scratch:
  - wavelength `2π / inv_freq` longer than `original_max / low_freq_factor` (8192): divide the
    frequency by `factor` (32), so slow dimensions cover 32× more positions;
  - wavelength shorter than `original_max / high_freq_factor` (2048): unchanged, so local
    word-order information stays sharp;
  - in between: linear blend, controlled by `smooth = (original_max / wavelen - low) / (high - low)`.
- `inv_freq` is computed exactly like transformers (`arange(int64)` → float32 → `1 / theta^x`).
  The test compares with `atol = 0`. The values live outside the module's buffers, so casting
  the model to float16 cannot round them.

## Grouped-query attention (GQA)

`num_heads` query heads share `num_kv_heads` K/V heads (Qwen2.5-0.5B: 14 query heads, 2 KV heads;
tiny models: 4 and 2). Each KV head serves `group = num_heads / num_kv_heads` *consecutive* query
heads, so the dense backend uses `repeat_interleave(group, dim=1)`. The point of GQA is the KV
cache: it stores `num_kv_heads` heads, so here it is 7× smaller than with full multi-head
attention. That matters directly for RQ1, because KV bytes per answer scale with `num_kv_heads`.

## Why a flattened batch

`forward(input_ids[T], positions[T], meta)` takes every new token of every sequence back to back,
with no padding. `AttentionMetadata.query_start_loc` (cumulative lengths) says where each sequence
starts.

- **No padding waste:** a 500-token Hindi prefill chunk plus 20 one-token decodes is 520 rows,
  not 21 × 500.
- **Continuous batching needs it:** in P3 a step mixes prefill chunks and decodes. Linear layers
  (most of the FLOPs) don't care which sequence a row belongs to, so they run as one big matmul.
  Only attention needs the sequence boundaries.
- **Explicit positions:** a chunk that starts at token 256 needs positions 256, 257, …;
  `prefill_positions()` derives them from `context_lens - query_lens`, so chunked prefill and
  decodes in P2/P3 reuse the same code.
- `compute_logits` runs only on the rows that need a next token (the last row of each sequence).
  For a 151,936-token vocabulary, that saves most of the lm_head cost during prefill.

## Other design choices

- **Strict loader:** builds on the `meta` device (no random init), then checks the checkpoint's
  tensor names and shapes against `expected_weight_shapes`. All problems are reported together.
  Tied embeddings are re-tied after `to_empty`, which creates new Parameters.
- **No transformers at serve time:** `ModelArgs` parses `config.json` itself and understands both
  the old (`rope_theta`, `rope_scaling`) and new (`rope_parameters`) layouts.
- **Rejected, not ignored:** sliding window, other RoPE types, partial rotary, non-SiLU
  activations, unknown architectures.

## Likely interview questions

1. **What does RoPE do, and why does it give relative position?** It rotates q and k by
   position-dependent angles. Since the rotations are orthogonal, `R_m q · R_n k = q · R_{n-m} k`,
   which depends only on `n - m`.
2. **What does llama3 RoPE scaling change?** It divides low frequencies (long wavelengths) by
   `factor` to extend the context, keeps high frequencies, and blends in between. Local order
   stays precise while distant positions stay distinguishable.
3. **Why compute `inv_freq` in float32 and keep it out of the buffers?** In float16, large
   positions × frequencies lose precision, and `model.half()` would cast buffers.
4. **What is GQA and why does it matter for serving?** Several query heads share one K/V head.
   The KV cache shrinks by `num_heads / num_kv_heads`, so more sequences fit per GPU at almost the
   same quality.
5. **Why `repeat_interleave` and not `repeat`?** Query heads `[0, 1]` belong to KV head 0,
   `[2, 3]` to KV head 1. `repeat` would pair them as 0, 1, 0, 1, which is wrong; a test catches it.
6. **Why a flattened, token-major batch?** No padding, prefills and decodes mix freely in one
   step, and linear layers see one large matmul. Only attention needs sequence boundaries.
7. **Why compute logits only for selected rows?** lm_head is `hidden × vocab` (896 × 151,936 for
   Qwen2.5-0.5B). During prefill only the last position's logits are needed.
8. **How do you know the model is correct?** Logits match transformers (float32, atol 1e-4) on
   tiny random Llama and Qwen2 models, at three prompt lengths and in a flattened batch. On GPU,
   the float16 Qwen2.5-0.5B check needs the same argmax and |Δ| ≤ 0.1.
9. **What differs between Llama and Qwen2 here?** Qwen2 has biases on q/k/v (not o or MLP),
   usually ties embeddings, and uses default RoPE with theta 1e6. Llama 3.2 uses llama3 scaling.
   Both are the same decoder otherwise.
10. **What happens if a checkpoint has an extra or missing tensor?** `load_model` raises one
    `WeightLoadError` listing every missing, unexpected and wrong-shape tensor. Nothing is
    skipped silently.

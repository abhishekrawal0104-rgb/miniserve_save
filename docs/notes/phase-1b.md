# Phase 1B — Paged KV cache and attention: how it works

## Files

| File | Role |
|---|---|
| `kv_cache/block_manager.py` | `BlockManager`: block tables, free list, watermark, slot mapping |
| `kv_cache/cache_engine.py` | `CacheEngine` (per-layer K/V tensors, `write_kv`), sizing helpers |
| `attention/base.py` | `AttentionMetadata.for_paged`, `positions()` |
| `attention/reference.py` | `PagedReferenceBackend` |
| `tests/paged_helpers.py` | `schedule_step` (a mini model-runner for tests), dense reference |

## Why paging: fragmentation

Without paging, a server reserves one contiguous KV region per request, sized for the *maximum*
length. If a request ends early, most of its region was never used (**internal fragmentation**).
When requests of different sizes come and go, free memory also gets split into gaps too small
for the next request (**external fragmentation**). The vLLM paper measured only 20–40% of KV
memory holding real tokens in earlier systems.

Paging borrows the operating-system idea. Memory is split into fixed **blocks** of B tokens
(16 by default), and each request has a **block table** that maps its logical block `i` to any
physical block. So:
- any free block can serve any request, and there is no external fragmentation;
- a request wastes at most `B - 1` slots, in its last block;
- a request grows one block at a time, as it generates.

This matters for RQ1. A Hindi answer needs more tokens, therefore more blocks, therefore fewer
concurrent answers fit. With paging, capacity is close to `num_blocks / blocks_per_answer`
instead of being lost to fragmentation, so the language effect is measured, not hidden in waste.

## Slot mapping

The KV tensor of a layer is `[num_blocks, B, n_kv_heads, head_dim]`. Viewed flat it is
`[num_blocks * B, n_kv_heads, head_dim]`, and the token at position `p` of a request lives at:

```
slot = block_table[p // B] * B + p % B
```

Each step, the model runner computes one slot per *new* token (`slot_mapping`, length T), and
every layer writes its new K/V with a single scatter: `flat_k[slot_mapping] = k`.

## The reference paged attention and the cost of its gather

For each sequence the backend:
1. builds the slots of positions `[0, context_len)` from the block table;
2. **gathers** `flat_k[slots]` and `flat_v[slots]`, which copies the sequence's whole context
   into a contiguous tensor;
3. runs SDPA with a **bottom-right causal mask**: new query `i` sits at position
   `context_len - query_len + i` and may see keys up to there.

One code path covers a whole prompt (`query_len == context_len`), a prefill chunk, a decode
(`query_len == 1`) and speculative verification (`query_len == k + 1`).

**Cost.** Each step copies every running sequence's full K/V for every layer:
`2 · n_layers · context_len · n_kv_heads · head_dim` elements per sequence. For decode, that copy
is as large as the attention computation itself and roughly doubles memory traffic. On top of
that comes a Python loop over sequences (many small kernel launches).

**What a kernel would change.** A paged-attention kernel (Triton, optional later) runs one
program per (sequence, head), walks the block table and reads each K/V block **in place** from
the cache, with an online softmax. That removes the copy and the temporary tensors, and handles
all sequences in one launch. It must give the same numbers as this reference path, which stays
as the correctness oracle.

## Design choices

- **All-or-nothing operations:** a failed `append_slots` leaves the request unchanged, so the
  scheduler (P3) can try a preemption and retry cleanly.
- **Watermark for admissions only:** new requests cannot take the last `watermark` blocks, but
  running ones can, so the reserve protects running requests from immediate preemption.
- **`truncate` frees a block only when it becomes empty:** speculative rollback (P7) shrinks a
  request by a few tokens without moving the surviving prefix.
- **Explicit mask, not `is_causal`:** SDPA's `is_causal` aligns top-left when there are fewer
  queries than keys, which is wrong for decodes; a test catches the swap.
- **Profiling subtracts the activation peak**, so the first full-budget step cannot run out of
  memory after the cache takes the rest.

## Likely interview questions

1. **What problem does paged attention solve?** KV-cache fragmentation. Contiguous per-request
   reservations waste memory on unused maximum lengths and leave unusable gaps. Fixed blocks and
   block tables let any free block serve any request.
2. **How do you find where token `p` is stored?** `slot = block_table[p // B] * B + p % B` in the
   flat `[num_blocks * B, heads, dim]` view.
3. **How big is a block in bytes?** `2 · n_layers · B · n_kv_heads · head_dim · bytes_per_elem`.
   For Qwen2.5-0.5B in float16 (24 layers, 2 KV heads, head_dim 64, B = 16) that is 196,608 bytes.
4. **What is the trade-off in choosing B?** Small B wastes less in the last block but needs longer
   block tables and more, smaller reads. Large B gives efficient reads but more waste per request.
   16 is the usual compromise.
5. **Why is the causal mask different for decodes?** The query is the *last* position, so it must
   see all `context_len` keys. A top-left-aligned mask would let it see only the first key.
6. **What does the watermark do?** It keeps a few blocks free from new admissions, so running
   requests can grow a little without being preempted immediately.
7. **What happens on speculative rollback?** `truncate(rid, accepted_len)` drops the rejected
   tokens; blocks that become empty go back to the free list. Stale K/V in a partly used block
   is overwritten by the next write.
8. **Why is the reference backend slow, and why keep it?** It copies each sequence's whole
   context every step and loops in Python. It is simple and obviously correct, so it is the
   oracle that a Triton kernel must match.
9. **How is the KV pool sized?** Either an explicit `kv_budget_bytes` (capacity experiments, so
   every language and model gets the same budget), or by profiling free GPU memory after the
   weights and one worst-case forward.
10. **How do you know the paged path is correct?** Random operation sequences check the
    block-manager invariants. Paged attention equals dense causal attention for chunks, decodes,
    mixed steps, GQA and B in {1, 16}. The full tiny model with the paged backend gives the same
    logits as the dense backend at every step.

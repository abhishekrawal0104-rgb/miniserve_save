# Phase 1C — Scheduler, engine and forced decoding: how it works

## Files

| File | Role |
|---|---|
| `scheduler/request.py` | `Request`, `RequestStatus` |
| `scheduler/policies.py` | `Policy` protocol, `FCFSPolicy`, `make_policy` |
| `scheduler/scheduler.py` | `Scheduler.schedule()` / `update()`, `SchedulerOutput` |
| `model_runner.py` | `ModelRunner`: SchedulerOutput → flattened tensors → logits for rows needing a token |
| `sampling.py` | `SamplingParams`, `Sampler` (greedy, temperature/top-p, forced) |
| `engine.py` | `LLMEngine`: `add_request`, `step`, `run_until_complete`, `from_config`, step trace |
| `clock.py` | `RealClock`, `ManualClock` (ms) |

## One engine step

```
schedule()  -> which requests run, and how many tokens each (decodes first, then prefill chunks)
execute()   -> one forward over the flattened batch; logits only for rows that need a token
sample()    -> next token per such row (greedy / sampled / forced + log-prob)
update()    -> advance num_computed, append tokens, stop checks, free finished requests
```

The key bookkeeping: `all_token_ids = prompt + output`, and `num_computed_tokens` counts the
tokens whose K/V is cached. A step computes the next `n` uncached tokens. When the cache reaches
`num_tokens`, the last row's logits give the next token, so a prefill becomes a decode on its own.

## Iteration-level batching

Older servers batched whole requests: a batch started together and ended when its **longest**
request ended, so short requests waited and their GPU slots sat idle. **Iteration-level
batching** (Orca) re-forms the batch every step. Finished requests leave at once, and waiting
requests join as soon as there is room (budget, `max_num_seqs`, KV blocks). The GPU stays busy,
and a request's latency depends on its own length, not on its batch-mates'.

## Stall-free chunked prefill

A prefill processes many tokens at once (compute-heavy). A decode processes one token per
request (memory-bound). If a 2,000-token Hindi prompt ran as one step, every running decode
would wait for it: a visible stall in time-per-output-token. Sarathi-Serve's fix, which we
follow:
1. schedule all running **decodes first** (one token each);
2. spend the **remaining token budget** on prefill chunks of at most that size.

So each step has a bounded size (`max_num_batched_tokens`), decodes never stall, and long
prompts are spread over several steps. That matters for RQ1/RQ3: high-token languages produce
longer prompts, and chunking stops them from hurting everyone else's latency (though their own
TTFT still grows with their token count).

## Why recompute instead of swap

When KV blocks run out, a victim (FCFS: the latest arrival) loses its blocks:
- **Swap** would copy its K/V to CPU memory and back later. That needs pinned CPU buffers,
  copy streams and bookkeeping, and PCIe bandwidth makes it slow for large caches.
- **Recompute** throws the K/V away. Later the request re-prefills prompt + generated tokens
  in chunks. Prefill is efficient (many tokens per forward), it needs no extra memory, and it
  reuses the existing code path: just `num_computed_tokens = 0`.

For 0.5B–3B models and moderate contexts, recompute is simpler and usually not slower. Outputs
are identical either way: the tests check token-for-token equality with and without preemption.

## What each timestamp means (ms, from the engine's clock)

| Field | Set when | Used for |
|---|---|---|
| `arrival_ts` | `add_request` | start of every latency |
| `first_scheduled_ts` | first step that includes the request | queueing delay = this − arrival |
| `first_token_ts` | end of the step that sampled the first output token | TTFT = this − arrival |
| `finish_ts` | end of the step that sampled the last token | end-to-end; TPOT, TPEW = (finish − first_token) / n or EEW |

Step ends are read after sampling. Sampling copies token ids to the CPU, which waits for the
GPU, so the times include the GPU work of that step.

## Forced decoding

The request carries `forced_output_ids`. Each step runs the model normally, records
`log_softmax(logits)[forced_id]`, and appends the forced id instead of a sampled one. Decode
work therefore depends only on how many tokens the content needs in that language, which is
exactly the RQ1 quantity, and the log-probs give NLL per EEW for the quantization study. EOS is
ignored under forced decoding.

## Likely interview questions

1. **What is continuous (iteration-level) batching?** The batch is rebuilt every forward step;
   requests join and leave between steps, instead of a batch living until its longest request ends.
2. **Why schedule decodes before prefills?** Decodes are latency-critical, one token each. Giving
   them the budget first means a long prompt can never stall them; prefills get the leftover budget
   in chunks.
3. **What does `max_num_batched_tokens` control?** The size, and so roughly the duration, of
   each step. Smaller means lower TPOT for running requests but slower prefills (more steps for
   TTFT); larger means the opposite.
4. **How does a prefill turn into a decode in this code?** When `num_computed_tokens` reaches
   `num_tokens`, the step's last row is sampled; afterwards one token remains uncached each step.
5. **Why recompute instead of swap?** No CPU buffers or copy streams. Prefill is efficient, and
   it is the same code path. Correctness: outputs are identical with and without preemption (tested).
6. **Which request gets preempted under FCFS, and why?** The latest arrival, so the oldest
   requests (which have waited longest) keep making progress.
7. **What prevents a request from preempting itself forever?** `add_request` rejects requests
   whose maximum context cannot fit in the pool (or in `max_model_len`).
8. **How is TTFT measured?** `first_token_ts - arrival_ts`, where `first_token_ts` is read at
   the end of the step that sampled the token, after the GPU has finished.
9. **What is forced decoding and why use it for the language study?** It feeds a fixed
   reference continuation instead of sampling, so every language produces the same content.
   Cost differences then come only from tokenization; the log-probs give NLL.
10. **How did you verify the engine?** Greedy outputs equal `transformers.generate` for 20
    prompts on tiny Llama and Qwen2 at six batch/budget settings. Preemption leaves outputs
    unchanged. Forced log-probs match transformers within 1e-4. Deliberately broken recompute
    and log-prob code made the tests fail.

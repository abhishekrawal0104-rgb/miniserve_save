# What It Costs to Serve Indian Languages — and a Fairer Scheduler

<!--
Rules for filling this template (Claude Code and human):
- Every number comes from results/<experiment>/<run_id>/summary.json. Put the run ID in an
  HTML comment right after it, for example "run: rq1_offline/20270312T101500Z".
- Missing result → write TODO(run needed). Never estimate.
- Ratios are paired comparisons on the same items; always give the 95% CI.
- Copy this file to docs/WRITEUP.md before filling it in.
-->

**Author:** Abhishek Kumar · **Code:** `<repo link>` · **Date:** `<date>`

## TL;DR

- Serving the same content in Hindi takes **{Y}×** the GPU time of English on `{model}`
  (95% CI {lo}–{hi}), and **{Z}%** fewer answers fit in the same KV-cache memory.
- Standard optimisations help less: speculative decoding speeds English up **{S_en}×** but Hindi
  only **{S_hi}×**; int4 quantization costs Hindi **{Q}×** more quality than English.
- Under load, token-fair scheduling leaves Hindi users with a **{A}×** p95 latency-per-word gap.
  A content-fair scheduler (CF-VTC) cuts it to **{B}×** for a **{C}%** throughput cost.

Figure 1 (headline): p95 latency per English-equivalent word by language, FCFS vs VTC-token vs
CF-VTC.

## 1. Why this matters

- Tokenizers split Indian-language text into more tokens than English (Ahia et al., 2023;
  Petrov et al., 2023). For Indian languages this was recently measured across nine tokenizers at
  the token and API-price level (Johny et al., 2026), with no serving experiments.
- A server doesn't charge per token, it runs out of GPU time and memory. More tokens mean longer
  prefill, more decode steps and more KV cache, so fewer users fit on one GPU, and optimisations
  tuned on English may help less.
- Questions: RQ1 (serving-level tax), RQ2 (compounding), RQ3 (fair scheduling), RQ4 (optional).

## 2. MiniServe

- Design in one paragraph: paged KV cache, chunked-prefill continuous batching (after Orca, vLLM
  and Sarathi-Serve), pluggable scheduling policies, forced and speculative decoding, int8.
- Correctness: matches `transformers` greedy outputs ({n} prompts, batch sizes 1–16).
- Speed: {X}% of vLLM's throughput on `{GPU}` for `{model}` (English workload), which is enough
  for measurement because every comparison is relative and cross-checked in vLLM (§6).

Figure 2: architecture diagram (from ARCHITECTURE §2).

## 3. RQ1 — The serving-level token tax

- Setup: parallel items from FLORES+/IN22, documents of p + q sentences, forced decoding so the
  content is identical, all costs per English-equivalent word (EEW).
- Table 1: token parity by language × tokenizer (13 languages, 5 tokenizers).
- Table 2: per-answer TTFT, decode time, KV bytes, capacity and cost per 1,000 answers for
  English, Hindi, Bengali, Tamil and Telugu on two models.
- Figure 3: tokens per EEW by language and tokenizer. Figure 4: answers per GiB of KV cache.
- Finding in one sentence: `{...}`.

## 4. RQ2 — Optimisations help Indian languages less

- Speculative decoding: acceptance rate, mean accepted length and speed-up by language
  (Figure 5). Compare with Yi et al. (2024) and Paudel et al. (2026).
- Quantization: change in NLL per EEW and chrF by language (Figure 6). Compare with
  Marchisio et al. (2024).
- Finding in one sentence: `{...}`.

## 5. RQ3 — Fair scheduling across languages

- Fairness definitions: token-fair (VTC; Sheng et al., 2024) vs content-fair (CF-VTC: the same
  algorithm with cost in EEW, using a per-language `kappa` from §3).
- Workloads: balanced EN/HI backlog, Hindi minority 20%, bursty Hindi, four languages.
- Figure 7: TPEW distributions by language and policy. Figure 8: price of fairness (answers/s)
  vs fairness gap, one point per policy.
- Simulated sweeps (labelled) and their GPU validation.
- Finding in one sentence: `{...}`.

## 6. Do the results hold in vLLM?

- Language ratios from MiniServe vs vLLM on the same GPU and items (Table 3). Tolerance fixed in
  advance: ±{t}%.

## 7. (Optional) RQ4 — A Hindi draft model

- Distilled draft vs original draft: acceptance and speed-up for Hindi.

## 8. Limitations

- Small models (1–3B) and one GPU type; larger models may differ.
- Parallel benchmark text is formal; conversational text (IN22-Conv) only if used.
- EEW treats English as the content reference; native-word and character normalisations are in
  the appendix.
- CF-VTC equalises content service, not latency; other fairness definitions are possible.
- Simulator results are approximate; GPU validation covers `{subset}`.

## 9. Reproduce

```text
git clone <repo> && cd miniserve
pip install -e ".[dev,bench]"
python -m miniserve.bench.run --config configs/experiments/rq1_tokenizer.yaml   # CPU
python scripts/gpu_run.py --config configs/experiments/rq1_offline.yaml         # GPU notebook
```

List every run ID used in this write-up in a table here.

## References

- Ahia et al. 2023. Do All Languages Cost the Same? Tokenization in the Era of Commercial
  Language Models. EMNLP.
- Agrawal et al. 2024. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.
  OSDI.
- Gala et al. 2023. IndicTrans2 (IN22 benchmark). TMLR.
- Johny, Ghosh and Sam. 2026. The Indic Token Tax in 2026. arXiv:2611.13058.
- Kwon et al. 2023. Efficient Memory Management for LLM Serving with PagedAttention. SOSP.
- Marchisio et al. 2024. How Does Quantization Affect Multilingual LLMs? Findings of EMNLP.
- Paudel et al. 2026. Speculative Decoding Across Languages. arXiv:2605.30580.
- Petrov et al. 2023. Language Model Tokenizers Introduce Unfairness Between Languages. NeurIPS.
- Sheng et al. 2024. Fairness in Serving Large Language Models. OSDI.
- Singh et al. 2024. IndicGenBench. ACL.
- Yi et al. 2024. Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized
  Drafters. arXiv:2406.16758.
- Yu et al. 2022. Orca: A Distributed Serving System for Transformer-Based Generative Models.
  OSDI.

Check every reference's venue and year against its official page before publishing.

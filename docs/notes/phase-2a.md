# Phase 2A (P5) — Tokenizer study: how it works

Run: `results/p5_tokenizer_tax/20261201T173937Z` (commit `f5b7e40`): o200k_base, Qwen2.5,
Gemma 3, Sarvam-1 and Llama 3.2 on 13 languages, FLORES+ devtest, NFC text. Llama 3.2 was
added on 2026-12-02 with `--resume` once Meta approved access; no code under `src/` or the
study configs changed between `f5b7e40` and the resume, and the four earlier tokenizers'
values were checked to be identical afterwards. Earlier runs on IndicGenBench
(`20261201T164253Z` raw text, `20261201T165908Z` NFC) are kept for the record and superseded.
Comparison with Johny et al. 2026: `docs/notes/p5-johny-comparison.md`.

## Pipeline

```
config (p5_tokenizer_tax.yaml) + registry (configs/tokenizers.yaml, pinned revisions)
  -> aligned items (FLORES+ devtest, or IndicGenBench on an access error; recorded in run.json)
  -> per tokenizer x language x item: tokens (no special tokens), EEW, native words, chars
  -> tokens.jsonl (ids and counts only) -> summary.json -> kappa.yaml (+ configs/calibration/)
  -> report.md + figures/tokenizer_parity.png
```

```
python -m miniserve.bench.run --config configs/experiments/p5_tokenizer_tax.yaml \
    --tokenizers qwen2.5,sarvam1,o200k_base          # open tokenizers now
python -m miniserve.bench.run --config ... --resume results/p5_tokenizer_tax/<run_id>  # add gated
python -m miniserve.bench.report results/p5_tokenizer_tax/<run_id>
```

## Metrics (`tokenizer_tax.summarize_tokens`)

| Key | Definition |
|---|---|
| `rho` | median over items of tok_L(i) / tok_en(i), same tokenizer; the headline parity |
| `rho_mean` | mean of the same per-item ratios |
| `rho_sum` | total tokens in L / total in English (Johny et al.'s definition, for comparison) |
| `tokens_per_eew` | total tokens / total EEW |
| `kappa` | total EEW / total tokens: content per token, used by CF-VTC (approved definition) |
| `kappa_item_median` | median of per-item EEW / tokens (recorded, not used) |

Every value has a 95% percentile bootstrap CI from resampling items (2,000 resamples, seed 0).
Items are resampled as pairs, so each language stays matched with English on the same sentence.

## Design choices

- **No special tokens.** BOS/EOS are a per-request constant, not a property of the language;
  counting them would shrink parity on short items. A test uses a tokenizer that adds BOS.
- **Tokenizer files only** (`allow_patterns`), at pinned commits; tiktoken verifies its own
  encoding file, and its version is recorded.
- **One pass.** Counting is deterministic (a rerun from a clean commit gave a byte-identical
  summary); the CI captures item-to-item variation, which is the real uncertainty.
- **Ratio of sums for kappa.** A scheduler converts token totals to content, so long items
  should weigh more; a median of per-item ratios lets short items dominate.
- **Resume per (tokenizer, language).** Gated tokenizers join the same run later; a run that
  counted one dataset refuses to resume on another.
- **Fallback only on access errors.** A misaligned or corrupt dataset is an error, never a
  reason to switch sources; the reason for any fallback is in run.json and the report.
- **IndicGenBench alignment by English sentence.** Its per-language files are shuffled
  differently (found in this phase), so positions cannot be used; see DECISIONS.

- **NFC normalisation (approved).** Every text is NFC-normalised after loading. IndicGenBench's
  Bengali, Assamese and Punjabi text is mostly not NFC, and Sarvam-1 counts the two forms
  differently; normalising removed the only disagreements with Johny et al.

## Likely interview questions

1. **What is token parity?** Tokens for a sentence in language L divided by tokens for the same
   sentence in English, with the same tokenizer. Above 1 means L pays more per unit of content.
2. **Why the median of per-item ratios as the headline?** It is robust to a few odd sentences
   and describes a typical request; the corpus-level ratio is also reported for comparison.
3. **Why do byte-level BPE tokenizers (Qwen, o200k) tax Indic scripts?** Each Indic character
   is 3 UTF-8 bytes; if the merges were learned mostly on English and code, few Indic byte
   sequences got merged, so a word splits into many tokens.
4. **Why is Sarvam-1 near parity for most Indic languages but not Urdu?** Its vocabulary was
   built for Indic scripts; Urdu uses the Arabic script, which it covers poorly.
5. **What is kappa and who uses it?** EEW per token for a (tokenizer, language): how much
   content one token carries. CF-VTC multiplies token costs by it so a client is charged for
   content, not tokens.
6. **Why bootstrap over items, not repeats?** Repeats are identical (deterministic); the
   uncertainty is which sentences happened to be in the sample.
7. **How did you check your numbers?** Hand-computed toy cases in tests, three deliberately
   inserted bugs caught by them, a clean rerun giving identical output, and agreement with an
   independent study within 1.3% on all 36 shared cells (run 20261201T165908Z).
8. **What caused the earlier disagreement?** Unicode normalisation of the source text
   (composed vs decomposed nukta letters), which affects SentencePiece tokenizers; NFC fixed it.
9. **How did you handle gated tokenizers (Llama 3.2, Gemma 3)?** They need accepted terms and
   a token. Until access arrived the run listed them under `tokenizers_pending` instead of
   silently dropping them, and each was added to the same run with `--resume`.
10. **Could dataset text leak into the repo?** tokens.jsonl is allow-listed to ids and counts,
    every string must be id-like, and the run folder was scanned for all 13,156 sentences.

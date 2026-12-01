# P5 vs Johny et al. 2026: tokenizer parity on the tokenizers both studies cover

Source run: `results/p5_tokenizer_tax/20261201T173937Z` (commit `f5b7e40`, clean, FLORES+
devtest, NFC text). Earlier runs on IndicGenBench are discussed at the end.
Paper: Arimbur, Ghosh and Sam, "The Indic Token Tax in 2026: Measuring Tokenizer Disparity and
Its Cost for the Languages of India", arXiv 2611.13058 v2 (15 Nov 2026), Table III.

This note compares numbers; it makes no claim of novelty. That paper measures tokenizers only
(no serving or GPU experiments) and excludes Llama 3 and Gemma 3 because they are gated.

## What is compared

| | This study | Johny et al. |
|---|---|---|
| Tokenizers in both | o200k_base, Qwen2.5 (1.5B-Instruct repo), Sarvam-1 | o200k_base, Qwen2.5 (7B-Instruct repo), Sarvam-1 |
| Data | FLORES+ devtest, 1,012 items, NFC | FLORES-200 dev+devtest, 2,009 sentences |
| Metric here | `rho_sum` = total tokens in L / total tokens in English | the same definition |
| Special tokens | none | none |

Our headline parity is the median of per-item ratios (`rho`); `rho_sum` exists to match the
paper's definition. Disagreement threshold fixed for this comparison: more than 5% relative
difference, flagged **!**. "diff" = (ours - paper) / paper.

## Results

| lang | o200k_base ours [95% CI] | paper | diff | qwen2.5 ours [95% CI] | paper | diff | sarvam1 ours [95% CI] | paper | diff |
|---|---|---|---|---|---|---|---|---|---|
| hin_Deva | 1.572 [1.556, 1.588] | 1.57 | +0.1% | 4.415 [4.359, 4.472] | 4.43 | -0.3% | 1.132 [1.120, 1.143] | 1.14 | -0.7% |
| ben_Beng | 1.712 [1.694, 1.729] | 1.72 | -0.5% | 5.026 [4.963, 5.082] | 5.04 | -0.3% | 1.119 [1.107, 1.130] | 1.11 | +0.8% |
| tam_Taml | 1.979 [1.958, 2.000] | 1.98 | -0.0% | 6.112 [6.035, 6.186] | 6.11 | +0.0% | 1.158 [1.146, 1.170] | 1.16 | -0.2% |
| tel_Telu | 1.929 [1.907, 1.951] | 1.94 | -0.6% | 6.994 [6.899, 7.089] | 7.02 | -0.4% | 1.152 [1.137, 1.169] | 1.16 | -0.7% |
| mar_Deva | 1.815 [1.797, 1.833] | 1.82 | -0.3% | 4.615 [4.558, 4.667] | 4.61 | +0.1% | 1.071 [1.061, 1.082] | 1.07 | +0.1% |
| guj_Gujr | 1.791 [1.773, 1.810] | 1.79 | +0.1% | 6.738 [6.652, 6.821] | 6.74 | -0.0% | 1.203 [1.190, 1.216] | 1.20 | +0.2% |
| kan_Knda | 1.968 [1.947, 1.987] | 1.98 | -0.6% | 6.920 [6.832, 7.007] | 6.93 | -0.1% | 1.214 [1.201, 1.227] | 1.23 | -1.3% |
| mal_Mlym | 1.957 [1.936, 1.978] | 1.95 | +0.3% | 7.226 [7.133, 7.314] | 7.23 | -0.1% | 1.356 [1.342, 1.371] | 1.35 | +0.5% |
| ory_Orya | 4.997 [4.939, 5.054] | 5.01 | -0.3% | 9.699 [9.568, 9.823] | 9.73 | -0.3% | 1.431 [1.416, 1.445] | 1.43 | +0.0% |
| pan_Guru | 2.620 [2.590, 2.649] | 2.62 | -0.0% | 7.277 [7.176, 7.377] | 7.26 | +0.2% | 1.258 [1.244, 1.271] | 1.25 | +0.6% |
| urd_Arab | 1.653 [1.636, 1.669] | 1.66 | -0.4% | 3.148 [3.111, 3.186] | 3.16 | -0.4% | 7.391 [7.291, 7.488] | 7.41 | -0.3% |
| asm_Beng | 1.996 [1.974, 2.016] | 2.00 | -0.2% | 5.386 [5.317, 5.445] | 5.41 | -0.4% | 2.762 [2.721, 2.801] | 2.77 | -0.3% |

All 36 shared cells agree within 1.3%; none is flagged.
Gemma 3 and Llama 3.2 are in this run but not in the paper, so they have no comparison column.

## Unicode normalisation (resolved)

Before FLORES+ access, the comparison used IndicGenBench FLORES-IN test. The first one used raw text (run `20261201T164253Z`, commit `74befc2`).
There, 33 of 36 cells agreed within 1.4%, but Sarvam-1 disagreed on three languages whose
source text is largely not in NFC form. After the approved change to NFC-normalise every text
(DECISIONS, 2026-12-01), the same three cells agree:

| Sarvam-1, rho_sum | raw text, run 164253Z (diff) | NFC, run 165908Z (diff) | paper |
|---|---|---|---|
| ben_Beng | 1.282 (+15.5%) | 1.119 (+0.8%) | 1.11 |
| pan_Guru | 1.387 (+11.0%) | 1.258 (+0.6%) | 1.25 |
| asm_Beng | 2.922 (+5.5%) | 2.762 (-0.3%) | 2.77 |

So the gap was the dataset's character encoding, not the tokenizer or the method: SentencePiece
vocabularies such as Sarvam-1's count the composed and decomposed forms differently, while the
byte-level tokenizers barely moved.

Llama 3.2 and Gemma 3 are in the current run but not in the paper (it excludes gated models),
so they have no comparison column.

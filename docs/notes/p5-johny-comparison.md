# P5 vs Johny et al. 2026: tokenizer parity on the tokenizers both studies cover

Source run: `results/p5_tokenizer_tax/20261201T164253Z` (commit `74befc2`, clean).
Paper: Arimbur, Ghosh and Sam, "The Indic Token Tax in 2026: Measuring Tokenizer Disparity and
Its Cost for the Languages of India", arXiv 2611.13058 v2 (15 Nov 2026), Table III.

This note compares numbers; it makes no claim of novelty. That paper measures tokenizers only
(no serving or GPU experiments) and excludes Llama 3 and Gemma 3 because they are gated.

## What is compared

| | This study | Johny et al. |
|---|---|---|
| Tokenizers in both | o200k_base, Qwen2.5 (1.5B-Instruct repo), Sarvam-1 | o200k_base, Qwen2.5 (7B-Instruct repo), Sarvam-1 |
| Data | IndicGenBench FLORES-IN test, 1,012 items (FLORES+ fallback: no HF_TOKEN yet) | FLORES-200 dev+devtest, 2,009 sentences |
| Metric here | `rho_sum` = total tokens in L / total tokens in English | the same definition |
| Special tokens | none | none |

Our headline parity is the median of per-item ratios (`rho`); `rho_sum` exists to match the
paper's definition. Disagreement threshold fixed for this comparison: more than 5% relative
difference, flagged **!**. "diff" = (ours - paper) / paper.

## Results

| lang | o200k_base ours [95% CI] | paper | diff | qwen2.5 ours [95% CI] | paper | diff | sarvam1 ours [95% CI] | paper | diff |
|---|---|---|---|---|---|---|---|---|---|
| hin_Deva | 1.573 [1.557, 1.589] | 1.57 | +0.2% | 4.415 [4.359, 4.471] | 4.43 | -0.3% | 1.144 [1.132, 1.155] | 1.14 | +0.3% |
| ben_Beng | 1.697 [1.680, 1.714] | 1.72 | -1.4% | 5.026 [4.966, 5.088] | 5.04 | -0.3% | 1.282 [1.264, 1.300] | 1.11 | +15.5% **!** |
| tam_Taml | 1.980 [1.958, 2.001] | 1.98 | -0.0% | 6.112 [6.034, 6.188] | 6.11 | +0.0% | 1.158 [1.147, 1.170] | 1.16 | -0.2% |
| tel_Telu | 1.929 [1.906, 1.952] | 1.94 | -0.6% | 6.994 [6.898, 7.092] | 7.02 | -0.4% | 1.153 [1.138, 1.169] | 1.16 | -0.6% |
| mar_Deva | 1.815 [1.798, 1.834] | 1.82 | -0.3% | 4.615 [4.560, 4.668] | 4.61 | +0.1% | 1.071 [1.061, 1.082] | 1.07 | +0.1% |
| guj_Gujr | 1.791 [1.773, 1.809] | 1.79 | +0.1% | 6.738 [6.651, 6.818] | 6.74 | -0.0% | 1.203 [1.189, 1.215] | 1.20 | +0.2% |
| kan_Knda | 1.969 [1.948, 1.990] | 1.98 | -0.6% | 6.920 [6.830, 7.009] | 6.93 | -0.1% | 1.215 [1.202, 1.229] | 1.23 | -1.2% |
| mal_Mlym | 1.957 [1.935, 1.977] | 1.95 | +0.3% | 7.226 [7.131, 7.316] | 7.23 | -0.1% | 1.357 [1.342, 1.371] | 1.35 | +0.5% |
| ory_Orya | 4.985 [4.930, 5.042] | 5.01 | -0.5% | 9.699 [9.569, 9.826] | 9.73 | -0.3% | 1.464 [1.448, 1.481] | 1.43 | +2.4% |
| pan_Guru | 2.618 [2.588, 2.647] | 2.62 | -0.1% | 7.277 [7.179, 7.376] | 7.26 | +0.2% | 1.387 [1.370, 1.406] | 1.25 | +11.0% **!** |
| urd_Arab | 1.653 [1.636, 1.669] | 1.66 | -0.4% | 3.148 [3.109, 3.187] | 3.16 | -0.4% | 7.391 [7.292, 7.490] | 7.41 | -0.3% |
| asm_Beng | 1.989 [1.968, 2.010] | 2.00 | -0.6% | 5.386 [5.320, 5.454] | 5.41 | -0.4% | 2.922 [2.880, 2.964] | 2.77 | +5.5% **!** |

33 of the 36 pairs agree within 1.4%. All three flagged pairs are **Sarvam-1** on Bengali,
Punjabi and Assamese, and ours are higher.

## Why the three Sarvam-1 cells disagree (open question)

IndicGenBench's Bengali, Assamese and Punjabi targets are largely not in Unicode NFC form
(nukta letters are often stored decomposed); NFC normalisation changes 609, 724 and 573 of the
1,012 items respectively (exploratory check, not a recorded run). Sarvam-1's SentencePiece
vocabulary is sensitive to this: in the same exploratory check, NFC lowered Sarvam-1's total
token counts for these three languages, while Qwen2.5's totals did not change (o200k_base was
not checked, but it agrees with the paper). If the FLORES-200 text the paper used is NFC (not
verified here), that would explain its lower Sarvam-1 values.

Whether to NFC-normalise text before tokenizing is a measurement decision for the human
(it changes the measured tax for SentencePiece tokenizers). Until it is decided, the
Sarvam-1 Bengali, Punjabi and Assamese values from this run should not be quoted.

Llama 3.2 and Gemma 3 are not in this run (gated; waiting for access) and are not in the paper.

# m1_batch_sweep — run 20261203T235448Z

- commit `66b07c69cbc438ed42eb0d4aab9868e4b2684603` (dirty: False), GPU Tesla T4, dtype float16, backend vllm_xformers
- data: indicgenbench_flores_in @ f8650438298d, grouping consecutive
- cells: median [95% bootstrap CI]

## vllm · batch

| batch size | lang | TTFT ms | decode tokens/s per request | output tokens/s | answers/s | EEW/s | peak KV MiB | peak GPU MiB |
|---|---|---|---|---|---|---|---|---|
| 1 | eng_Latn | 21.08 [20.86, 21.36] | 144 [143, 148] | 137.9 [137.6, 142.3] | 2.514 [2.509, 2.594] | 110 [109.8, 113.5] | 2.625 [2.625, 2.625] | - |
| 4 | eng_Latn | 21.65 [21.5, 21.8] | 142.8 [142.7, 143] | 437.2 [436.6, 437.7] | 7.97 [7.96, 7.98] | 348.7 [348.2, 349.1] | 7.312 [7.312, 7.312] | - |
| 16 | eng_Latn | 63.55 [63, 64.01] | 112.4 [112.1, 112.7] | 1176 [1175, 1176] | 21.43 [21.42, 21.44] | 937.7 [937.2, 937.9] | 25.12 [25.12, 25.12] | - |
| 64 | eng_Latn | 188.8 [160.9, 191.6] | 55.26 [54.85, 55.76] | 2277 [2275, 2282] | 41.5 [41.48, 41.59] | 1816 [1815, 1820] | 91.5 [91.5, 91.5] | - |

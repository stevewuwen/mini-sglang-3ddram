# mini-sglang CPU Benchmark Evolution Report

Baseline tag: `00_baseline_torch` | Total tracked runs: `2`

## 1. Benchmark Run Registry

| Tag                 | Timestamp (UTC)     | Git        | CPU                                      | Threads | E2E Dtype | Enabled C++ Ops     |
| :------------------ | :------------------ | :--------- | :--------------------------------------- | ------: | :-------- | :------------------ |
| `00_baseline_torch` | 2026-12-12 16:35:49 | `15166e4*` | Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz |      32 | float32   | none (pure PyTorch) |
| `01_cpp_paged_attn` | 2026-12-12 16:56:01 | `15166e4*` | Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz |      32 | float32   | paged_attention     |

## 2. End-to-End Inference Performance

### Workload: `bs1_latency` (bs=1, prompt=256, prefix=0, decode=32)

| Tag                 | TTFT (ms) | Prefill (tok/s) | Prefill vs `00_baseline_torch` | TPOT (ms/step) | Decode (tok/s) | Decode vs `00_baseline_torch` | Total (tok/s) | Total vs `00_baseline_torch` | Peak RSS (MiB) |
| :------------------ | --------: | --------------: | -----------------------------: | -------------: | -------------: | ----------------------------: | ------------: | ---------------------------: | -------------: |
| `00_baseline_torch` |    119.66 |         2225.11 |                          1.00x |          23.93 |          42.07 |                         1.00x |        334.26 |                        1.00x |         1781.3 |
| `01_cpp_paged_attn` |    136.46 |         2097.20 |                          0.94x |          22.84 |          44.72 |                         1.06x |        348.52 |                        1.04x |         1761.0 |

### Workload: `bs4_shared_prefix` (bs=4, prompt=512, prefix=256, decode=32)

| Tag                 | TTFT (ms) | Prefill (tok/s) | Prefill vs `00_baseline_torch` | TPOT (ms/step) | Decode (tok/s) | Decode vs `00_baseline_torch` | Total (tok/s) | Total vs `00_baseline_torch` | Peak RSS (MiB) |
| :------------------ | --------: | --------------: | -----------------------------: | -------------: | -------------: | ----------------------------: | ------------: | ---------------------------: | -------------: |
| `00_baseline_torch` |    304.90 |         3366.78 |                          1.00x |          39.46 |         101.97 |                         1.00x |        750.21 |                        1.00x |         2043.7 |
| `01_cpp_paged_attn` |    325.02 |         3262.77 |                          0.97x |          28.94 |         143.07 |                         1.40x |        962.79 |                        1.28x |         2032.8 |

## 3. Per-Operator Time Breakdown (`--profile-ops`)

### Breakdown: `bs1_latency`

#### Prefill Phase (avg ms/step & % share)

| Stage      |     `00_baseline_torch` |     `01_cpp_paged_attn` |
| :--------- | ----------------------: | ----------------------: |
| Embedding  |         0.072 ms (0.1%) |         0.081 ms (0.1%) |
| RMSNorm    |       15.083 ms (13.5%) |       14.887 ms (13.3%) |
| Linear     |       63.221 ms (56.8%) |       67.735 ms (60.4%) |
| RoPE       |        10.139 ms (9.1%) |        10.116 ms (9.0%) |
| StoreKV    |         4.131 ms (3.7%) |         4.307 ms (3.8%) |
| Attention  |       13.049 ms (11.7%) |         9.277 ms (8.3%) |
| Activation |         2.560 ms (2.3%) |         2.742 ms (2.4%) |
| Sampler    |         0.104 ms (0.1%) |         0.092 ms (0.1%) |
| Other      |         3.002 ms (2.7%) |         2.907 ms (2.6%) |
| **TOTAL**  | **111.361 ms (100.0%)** | **112.144 ms (100.0%)** |

> Latest (`01_cpp_paged_attn`) top non-Linear prefill hotspot: **RMSNorm** (14.887 ms/step, 13.3%).

#### Decode Phase (avg ms/step & % share)

| Stage      |    `00_baseline_torch` |    `01_cpp_paged_attn` |
| :--------- | ---------------------: | ---------------------: |
| Embedding  |        0.036 ms (0.1%) |        0.042 ms (0.2%) |
| RMSNorm    |       3.736 ms (15.0%) |       3.642 ms (16.3%) |
| Linear     |      13.049 ms (52.4%) |      12.903 ms (57.7%) |
| RoPE       |        2.021 ms (8.1%) |        2.081 ms (9.3%) |
| StoreKV    |        0.766 ms (3.1%) |        0.778 ms (3.5%) |
| Attention  |       3.302 ms (13.3%) |        1.020 ms (4.6%) |
| Activation |        0.460 ms (1.8%) |        0.451 ms (2.0%) |
| Sampler    |        0.086 ms (0.3%) |        0.087 ms (0.4%) |
| Other      |        1.439 ms (5.8%) |        1.367 ms (6.1%) |
| **TOTAL**  | **24.894 ms (100.0%)** | **22.371 ms (100.0%)** |

> Latest (`01_cpp_paged_attn`) top non-Linear decode hotspot: **RMSNorm** (3.642 ms/step, 16.3%).

### Breakdown: `bs4_shared_prefix`

#### Prefill Phase (avg ms/step & % share)

| Stage      |     `00_baseline_torch` |     `01_cpp_paged_attn` |
| :--------- | ----------------------: | ----------------------: |
| Embedding  |         0.142 ms (0.0%) |         0.168 ms (0.1%) |
| RMSNorm    |        25.980 ms (8.4%) |        29.122 ms (9.4%) |
| Linear     |      161.264 ms (52.3%) |      164.295 ms (52.8%) |
| RoPE       |        16.296 ms (5.3%) |        16.028 ms (5.1%) |
| StoreKV    |         4.291 ms (1.4%) |         5.296 ms (1.7%) |
| Attention  |       68.234 ms (22.1%) |       69.767 ms (22.4%) |
| Activation |        11.309 ms (3.7%) |        12.362 ms (4.0%) |
| Sampler    |         0.123 ms (0.0%) |         0.139 ms (0.0%) |
| Other      |        20.887 ms (6.8%) |        14.155 ms (4.5%) |
| **TOTAL**  | **308.527 ms (100.0%)** | **311.331 ms (100.0%)** |

> Latest (`01_cpp_paged_attn`) top non-Linear prefill hotspot: **Attention** (69.767 ms/step, 22.4%).

#### Decode Phase (avg ms/step & % share)

| Stage      |    `00_baseline_torch` |    `01_cpp_paged_attn` |
| :--------- | ---------------------: | ---------------------: |
| Embedding  |        0.040 ms (0.1%) |        0.043 ms (0.2%) |
| RMSNorm    |       4.311 ms (10.8%) |       4.246 ms (14.9%) |
| Linear     |      15.490 ms (38.9%) |      15.642 ms (55.0%) |
| RoPE       |        2.418 ms (6.1%) |        2.373 ms (8.3%) |
| StoreKV    |        0.830 ms (2.1%) |        0.924 ms (3.2%) |
| Attention  |      14.291 ms (35.9%) |       2.926 ms (10.3%) |
| Activation |        0.707 ms (1.8%) |        0.691 ms (2.4%) |
| Sampler    |        0.102 ms (0.3%) |        0.106 ms (0.4%) |
| Other      |        1.590 ms (4.0%) |        1.490 ms (5.2%) |
| **TOTAL**  | **39.780 ms (100.0%)** | **28.442 ms (100.0%)** |

> Latest (`01_cpp_paged_attn`) top non-Linear decode hotspot: **RMSNorm** (4.246 ms/step, 14.9%).

## 4. Single-Operator Micro-Benchmarks

### Operator: `paged_attention`

| Dtype    | Case                                   | `00_baseline_torch` med (ms) | `01_cpp_paged_attn` med (ms) | `01_cpp_paged_attn` BW / GFLOPS | Speedup (`00_baseline_torch` → `01_cpp_paged_attn`) |
| :------- | :------------------------------------- | ---------------------------: | ---------------------------: | ------------------------------: | --------------------------------------------------: |
| float32  | `decode_bs1_k512_ps1`                  |               0.2337 (torch) |                 0.0443 (cpp) |                      47.76 GB/s |                                               5.28x |
| float32  | `decode_bs1_k2048_ps1`                 |               0.6585 (torch) |                 0.1660 (cpp) |                      50.63 GB/s |                                               3.97x |
| float32  | `decode_bs8_k512_ps1`                  |               1.7802 (torch) |                 0.1251 (cpp) |                     135.11 GB/s |                                              14.23x |
| float32  | `decode_bs8_k2048_ps1`                 |               4.7411 (torch) |                 0.5972 (cpp) |                     112.59 GB/s |                                               7.94x |
| float32  | `prefill_bs1_q128_k128_ps1`            |               0.3329 (torch) |                 0.1368 (cpp) |                   494.38 GFLOPS |                                               2.43x |
| float32  | `prefill_bs1_q512_k512_ps1`            |               1.3592 (torch) |                 2.6549 (cpp) |                   405.23 GFLOPS |                                               0.51x |
| float32  | `chunked_prefill_q128_k1024_ps1`       |               1.2249 (torch) |                 2.5290 (cpp) |                   398.25 GFLOPS |                                               0.48x |
| float32  | `prefix_cache_hit_q64_k2048_ps1`       |               1.4248 (torch) |                 2.6410 (cpp) |                   400.31 GFLOPS |                                               0.54x |
| float32  | `mixed_batch_p128_c64_d512_d2048_ps1`  |               1.9789 (torch) |                 2.4385 (cpp) |                   249.73 GFLOPS |                                               0.81x |
| float32  | `decode_bs1_k512_ps16`                 |               0.2326 (torch) |                 0.0367 (cpp) |                      57.57 GB/s |                                               6.34x |
| float32  | `decode_bs1_k2048_ps16`                |               0.5997 (torch) |                 0.1677 (cpp) |                      50.11 GB/s |                                               3.58x |
| float32  | `decode_bs8_k512_ps16`                 |               1.7365 (torch) |                 0.0784 (cpp) |                     215.62 GB/s |                                              22.14x |
| float32  | `decode_bs8_k2048_ps16`                |               4.7548 (torch) |                 0.4577 (cpp) |                     146.91 GB/s |                                              10.39x |
| float32  | `prefill_bs1_q128_k128_ps16`           |               0.3341 (torch) |                 0.1357 (cpp) |                   498.44 GFLOPS |                                               2.46x |
| float32  | `prefill_bs1_q512_k512_ps16`           |               1.3474 (torch) |                 1.5591 (cpp) |                   690.03 GFLOPS |                                               0.86x |
| float32  | `chunked_prefill_q128_k1024_ps16`      |               1.1952 (torch) |                 1.4481 (cpp) |                   695.50 GFLOPS |                                               0.83x |
| float32  | `prefix_cache_hit_q64_k2048_ps16`      |               1.5538 (torch) |                 1.5518 (cpp) |                   681.28 GFLOPS |                                               1.00x |
| float32  | `mixed_batch_p128_c64_d512_d2048_ps16` |               2.0877 (torch) |                 2.2871 (cpp) |                   266.26 GFLOPS |                                               0.91x |
| bfloat16 | `decode_bs1_k512_ps1`                  |               0.2895 (torch) |                 0.0217 (cpp) |                      48.68 GB/s |                                              13.33x |
| bfloat16 | `decode_bs1_k2048_ps1`                 |               0.8846 (torch) |                 0.0852 (cpp) |                      49.34 GB/s |                                              10.39x |
| bfloat16 | `decode_bs8_k512_ps1`                  |               2.2385 (torch) |                 0.0597 (cpp) |                     141.60 GB/s |                                              37.49x |
| bfloat16 | `decode_bs8_k2048_ps1`                 |               7.0619 (torch) |                 0.3813 (cpp) |                      88.16 GB/s |                                              18.52x |
| bfloat16 | `prefill_bs1_q128_k128_ps1`            |               0.2121 (torch) |                 0.1075 (cpp) |                   629.34 GFLOPS |                                               1.97x |
| bfloat16 | `prefill_bs1_q512_k512_ps1`            |               1.2622 (torch) |                 1.2009 (cpp) |                   895.89 GFLOPS |                                               1.05x |
| bfloat16 | `chunked_prefill_q128_k1024_ps1`       |               1.0524 (torch) |                 1.2062 (cpp) |                   835.01 GFLOPS |                                               0.87x |
| bfloat16 | `prefix_cache_hit_q64_k2048_ps1`       |               0.9428 (torch) |                 1.3331 (cpp) |                   793.07 GFLOPS |                                               0.71x |
| bfloat16 | `mixed_batch_p128_c64_d512_d2048_ps1`  |               2.0320 (torch) |                 1.8772 (cpp) |                   324.39 GFLOPS |                                               1.08x |
| bfloat16 | `decode_bs1_k512_ps16`                 |               0.2882 (torch) |                 0.0201 (cpp) |                      52.47 GB/s |                                              14.31x |
| bfloat16 | `decode_bs1_k2048_ps16`                |               0.8918 (torch) |                 0.1122 (cpp) |                      37.46 GB/s |                                               7.95x |
| bfloat16 | `decode_bs8_k512_ps16`                 |               2.2172 (torch) |                 0.0860 (cpp) |                      98.32 GB/s |                                              25.78x |
| bfloat16 | `decode_bs8_k2048_ps16`                |               7.0158 (torch) |                 0.3281 (cpp) |                     102.46 GB/s |                                              21.38x |
| bfloat16 | `prefill_bs1_q128_k128_ps16`           |               0.2101 (torch) |                 0.1616 (cpp) |                   418.55 GFLOPS |                                               1.30x |
| bfloat16 | `prefill_bs1_q512_k512_ps16`           |               1.0008 (torch) |                 2.0727 (cpp) |                   519.05 GFLOPS |                                               0.48x |
| bfloat16 | `chunked_prefill_q128_k1024_ps16`      |               0.9515 (torch) |                 1.1931 (cpp) |                   844.16 GFLOPS |                                               0.80x |
| bfloat16 | `prefix_cache_hit_q64_k2048_ps16`      |               0.9492 (torch) |                 1.2224 (cpp) |                   864.91 GFLOPS |                                               0.78x |
| bfloat16 | `mixed_batch_p128_c64_d512_d2048_ps16` |               2.0274 (torch) |                 1.8697 (cpp) |                   325.70 GFLOPS |                                               1.08x |

### Operator: `rmsnorm`

| Dtype    | Case                                     | `00_baseline_torch` med (ms) | `01_cpp_paged_attn` med (ms) | `01_cpp_paged_attn` BW / GFLOPS | Speedup (`00_baseline_torch` → `01_cpp_paged_attn`) |
| :------- | :--------------------------------------- | ---------------------------: | ---------------------------: | ------------------------------: | --------------------------------------------------: |
| float32  | `rmsnorm_2d_1x2048`                      |               0.0328 (torch) |               0.0336 (torch) |                       0.73 GB/s |                                               0.98x |
| float32  | `rmsnorm_2d_8x2048`                      |               0.0408 (torch) |               0.0410 (torch) |                       3.39 GB/s |                                               1.00x |
| float32  | `rmsnorm_2d_512x2048`                    |               0.0706 (torch) |               0.0732 (torch) |                     114.78 GB/s |                                               0.97x |
| float32  | `rmsnorm_3d_qknorm_512x16x128_noncontig` |               0.3031 (torch) |               0.3137 (torch) |                      26.74 GB/s |                                               0.97x |
| bfloat16 | `rmsnorm_2d_1x2048`                      |               0.0486 (torch) |               0.0491 (torch) |                       0.25 GB/s |                                               0.99x |
| bfloat16 | `rmsnorm_2d_8x2048`                      |               0.0630 (torch) |               0.0645 (torch) |                       1.08 GB/s |                                               0.98x |
| bfloat16 | `rmsnorm_2d_512x2048`                    |               0.1263 (torch) |               0.1284 (torch) |                      32.69 GB/s |                                               0.98x |
| bfloat16 | `rmsnorm_3d_qknorm_512x16x128_noncontig` |               0.4364 (torch) |               0.4347 (torch) |                       9.65 GB/s |                                               1.00x |

### Operator: `fused_add_rmsnorm`

| Dtype    | Case                         | `00_baseline_torch` med (ms) | `01_cpp_paged_attn` med (ms) | `01_cpp_paged_attn` BW / GFLOPS | Speedup (`00_baseline_torch` → `01_cpp_paged_attn`) |
| :------- | :--------------------------- | ---------------------------: | ---------------------------: | ------------------------------: | --------------------------------------------------: |
| float32  | `fused_add_rmsnorm_1x2048`   |               0.0438 (torch) |               0.0449 (torch) |                       0.91 GB/s |                                               0.97x |
| float32  | `fused_add_rmsnorm_8x2048`   |               0.0603 (torch) |               0.0635 (torch) |                       4.25 GB/s |                                               0.95x |
| float32  | `fused_add_rmsnorm_512x2048` |               0.1154 (torch) |               0.1496 (torch) |                     112.17 GB/s |                                               0.77x |
| bfloat16 | `fused_add_rmsnorm_1x2048`   |               0.0646 (torch) |               0.0646 (torch) |                       0.32 GB/s |                                               1.00x |
| bfloat16 | `fused_add_rmsnorm_8x2048`   |               0.0867 (torch) |               0.0872 (torch) |                       1.55 GB/s |                                               0.99x |
| bfloat16 | `fused_add_rmsnorm_512x2048` |               0.1784 (torch) |               0.2288 (torch) |                      36.67 GB/s |                                               0.78x |

### Operator: `rope`

| Dtype    | Case                                 | `00_baseline_torch` med (ms) | `01_cpp_paged_attn` med (ms) | `01_cpp_paged_attn` BW / GFLOPS | Speedup (`00_baseline_torch` → `01_cpp_paged_attn`) |
| :------- | :----------------------------------- | ---------------------------: | ---------------------------: | ------------------------------: | --------------------------------------------------: |
| float32  | `rope_n1_hq16_hkv4_d128_noncontig`   |               0.1025 (torch) |               0.1017 (torch) |                       0.21 GB/s |                                               1.01x |
| float32  | `rope_n8_hq16_hkv4_d128_noncontig`   |               0.1237 (torch) |               0.1225 (torch) |                       1.37 GB/s |                                               1.01x |
| float32  | `rope_n512_hq16_hkv4_d128_noncontig` |               0.4426 (torch) |               0.4511 (torch) |                      23.83 GB/s |                                               0.98x |
| bfloat16 | `rope_n1_hq16_hkv4_d128_noncontig`   |               0.1160 (torch) |               0.1148 (torch) |                       0.09 GB/s |                                               1.01x |
| bfloat16 | `rope_n8_hq16_hkv4_d128_noncontig`   |               0.1424 (torch) |               0.1417 (torch) |                       0.61 GB/s |                                               1.00x |
| bfloat16 | `rope_n512_hq16_hkv4_d128_noncontig` |               0.4966 (torch) |               0.5118 (torch) |                      10.76 GB/s |                                               0.97x |

### Operator: `silu_and_mul`

| Dtype    | Case                     | `00_baseline_torch` med (ms) | `01_cpp_paged_attn` med (ms) | `01_cpp_paged_attn` BW / GFLOPS | Speedup (`00_baseline_torch` → `01_cpp_paged_attn`) |
| :------- | :----------------------- | ---------------------------: | ---------------------------: | ------------------------------: | --------------------------------------------------: |
| float32  | `silu_and_mul_1x11008`   |               0.0154 (torch) |               0.0153 (torch) |                       4.33 GB/s |                                               1.01x |
| float32  | `silu_and_mul_8x11008`   |               0.0389 (torch) |               0.0389 (torch) |                      13.58 GB/s |                                               1.00x |
| float32  | `silu_and_mul_512x11008` |               0.1352 (torch) |               0.2279 (torch) |                     148.41 GB/s |                                               0.59x |
| bfloat16 | `silu_and_mul_1x11008`   |               0.0171 (torch) |               0.0170 (torch) |                       1.94 GB/s |                                               1.00x |
| bfloat16 | `silu_and_mul_8x11008`   |               0.0418 (torch) |               0.0434 (torch) |                       6.09 GB/s |                                               0.96x |
| bfloat16 | `silu_and_mul_512x11008` |               0.1175 (torch) |               0.1869 (torch) |                      90.45 GB/s |                                               0.63x |

### Operator: `store_kv`

| Dtype    | Case                              | `00_baseline_torch` med (ms) | `01_cpp_paged_attn` med (ms) | `01_cpp_paged_attn` BW / GFLOPS | Speedup (`00_baseline_torch` → `01_cpp_paged_attn`) |
| :------- | :-------------------------------- | ---------------------------: | ---------------------------: | ------------------------------: | --------------------------------------------------: |
| float32  | `store_kv_decode_n1_hkv4_d128`    |               0.0306 (torch) |               0.0305 (torch) |                       0.27 GB/s |                                               1.00x |
| float32  | `store_kv_decode_n8_hkv4_d128`    |               0.0417 (torch) |               0.0421 (torch) |                       1.56 GB/s |                                               0.99x |
| float32  | `store_kv_prefill_n512_hkv4_d128` |               0.0524 (torch) |               0.0655 (torch) |                      64.06 GB/s |                                               0.80x |
| bfloat16 | `store_kv_decode_n1_hkv4_d128`    |               0.0303 (torch) |               0.0305 (torch) |                       0.13 GB/s |                                               0.99x |
| bfloat16 | `store_kv_decode_n8_hkv4_d128`    |               0.0413 (torch) |               0.0410 (torch) |                       0.80 GB/s |                                               1.01x |
| bfloat16 | `store_kv_prefill_n512_hkv4_d128` |               0.0529 (torch) |               0.0655 (torch) |                      32.06 GB/s |                                               0.81x |

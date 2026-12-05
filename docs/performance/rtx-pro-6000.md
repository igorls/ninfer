# RTX PRO 6000 workstation records (fork)

These results were measured on the fork's RTX PRO 6000 Blackwell 96 GB workstation and, where a
section says so, on Colab G4 VMs with the same GPU in its Server Edition. The first section records
the 2026-10-14 kernel and runtime optimizations for `Qwen3.8-27B` (`qwen3_5`) and
`Qwen3.8-Flash-Next` (`qwen4_exp`); the second compares weight profiles; the next three compare the
fork line with the previous release build; the others are records of the fork's pre-v3 engine
(`research/qwen4-flash-next`), taken beside other desktop GPU work. They do not follow every rule of
the [publication methodology](methodology.md); each section states its own conditions.

## RTX PRO 6000 kernel and runtime optimizations (2026-10-14)

### Phase 1: `Qwen3.8-27B` (`qwen3_5` Dense)

Changes applied to the `qwen3_5` dense execution path and `sm_120a` operators:

- **MTP FFN & post-attention fusion (`src/models/qwen3_5/program/mtp.cpp`):** Replaced four separate
  kernels (`linear(w_gate)`, `linear(w_up)`, `swiglu`, `linear(w_down)`, `residual_add`) with two
  fused ops (`linear_swiglu` + `linear_add`), and fused `linear(wo)` + `residual_add` into
  `linear_add(wo, residual)` across both `prefill_mtp` and `forward_mtp_tokens`.
- **Fused FP8 GDN input+conv1d for `B = 1, W <= 4` (`src/ops/gdn_input_proj/fp8/`):** Extended the
  single-kernel `fp8_a16_gdn_input_decode_vec_kernel` with a `MultiToken = true` path handling
  contiguous single-request MTP verification windows (`B = 1, W in [2, 4]`) with exact sequential
  depthwise conv1d causal history updates across columns, eliminating two intermediate launches and
  144 KB of global memory traffic per GDN layer (`48` layers).
- **NVFP4 `linear_swiglu` `SmallTFusedA16` extended to `T <= 8` (`src/ops/linear_swiglu/nvfp4/`):**
  Extended the register-resident activation path from `T <= 6` to `T <= 8` so DFlash2 `K=7` (`T=8`)
  and `concurrency=8` decode stay on the fused register-resident path.
- **188-SM `WaveCtas` retuning (`src/ops/linear/fp8/shapes/`, `src/ops/linear_add/fp8/`,
  `src/ops/linear_swiglu/fp8/`, `src/ops/attn_input_proj/fp8/`, `src/ops/gdn_input_proj/fp8/`):**
  Retuned `WaveCtas` in the FP8 A8 TMA Split-K schedules from RTX 5090 (`170` SMs, `336` CTAs) to
  RTX PRO 6000 (`188` SMs, `376` CTAs = `2 * 188`) for `T <= 256` (`n6144_k5120`, `n12288_k5120`,
  `n14336_k5120`, `n34816_k5120`, `n5120_k4096`, `n5120_k6144`, `n5120_k17408`).

Workstation verification (`RTX PRO 6000 Blackwell`, Windows 11, MSVC 19.50, CUDA 13.3, live
supervised `ninfer-serve` on `qwen3_8_27b_nvfp4_dflash2.ninfer` with `--spec mtp --draft-tokens 5
--lm-head-draft --kv-dtype fp8 --max-concurrency 8`):

- Unit tests: `ninfer_gdn_input_proj_fp8_test`, `ninfer_linear_swiglu_nvfp4_test`,
  `ninfer_linear_fp8_a8_test`, `ninfer_linear_add_fp8_test`, `ninfer_linear_swiglu_fp8_test`, and
  `ninfer_attn_input_proj_fp8_test` all pass against their independent FP32/FP64 oracles.
- Live serving sanity check (`127.0.0.1:8099`): multi-turn `/v1/chat/completions` (`#chat` route)
  reached **`201.4 tok/s`** (`296` tokens in `1.47 s`, Turn 1) and **`228.3 tok/s`** (`151` tokens in
  `0.66 s`, Turn 2 with KV prefix reuse); `/v1/systemone` completed in **`264 ms`**.

### Phase 2: `Qwen3.8-Flash-Next` (`qwen4_exp` Hybrid MoE, Colab G4)

Measured on a Colab G4 VM (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 96 GB, Linux, CUDA 13.3,
driver 580.126.20) on the derived v3 artifact `qwen3_8_flash_next_mixed.ninfer` (`3cade505298b...`,
49 layers of 512 NVFP4-bank experts with top-10 + 1 shared expert, `H = 2560`, `I = 640`).

Changes applied to `qwen4_exp` and its `K = 2560` / NVFP4-bank MoE operators:

1. **BF16 `K = 2560` multi-token `T = 2..7` whole-call specializations
   (`src/ops/linear/bf16/shapes/k2560.cu`):** Added `DecodeBatch`, `DecodeBatchDirect`, and
   `DecodeBatchDirect8` templates for `T = 2, 3, 4, 5, 6, 7` and `NarrowDecodeBatch6` /
   `NarrowDecodeBatch8` (`T = 2..8` and `9..48`) so `lm_head` (`[248320, 2560]`), PLE (`[10240, 2560]`),
   QSA (`[13312, 2560]`), and `wo` (`[2560, 2560]`) read weight tiles once per verification batch
   instead of splitting odd token counts (`T = 3, 5, 6, 7`) across multiple kernel launches.
2. **NVFP4-bank Sparse MoE router + decode pipeline (`src/ops/linear/nvfp4/nvfp4_a16_gemv.cuh`,
   `src/ops/sparse_moe/nvfp4_bank/nvfp4_bank_moe.h`, `route.cu`, `decode.cu`):**
   - Added `nvfp4_a16_dot2560_pair_t` (`#pragma unroll 4` outer loop over 80 scale groups, loading
     `weight_scales_a` and `weight_scales_b` once per 4-group iteration and pipelining four `uint4`
     packed-byte loads per matrix) for `nvfp4_moe_decode_gate_up_kernel`.
   - Unrolled `nvfp4_moe_router_GEMV_kernel` across 4 token rows per outer weight load while keeping
     `kScoreRowsPerBlock = 4` (`129` blocks of 4 warps = 1 wave on 188 SMs).
   - Eliminated unused `smem_products` shared-memory writes in `nvfp4_moe_decode_gate_up_kernel`
     (shrinking dynamic shared memory from `34,688` to `20,608` bytes so 4 CTAs/SM fit in 100 KB).
   - Introduced a hybrid selection + reduction crossover at `kNvfp4MoePreselectMinTokens = 6`:
     for `T <= 5`, `nvfp4_moe_decode_gate_up_kernel<false>` selects the routed expert rank inline in
     warp 0 (avoiding a separate selection kernel launch); for `T >= 6`, `nvfp4_moe_route` launches
     `nvfp4_moe_select_kernel` once to precompute `selected_indices[T, 10]` and
     `selected_weights[T, 10]`, and `nvfp4_moe_decode_down_row_kernel<true>` cooperatively stages
     `products[11, 640]` into `14,080` bytes of shared memory before the 8 warps reduce `H = 2560`.
3. **Bounded MTP proposal loop (`src/models/qwen4_exp/program/mtp.cpp`):** Bounded autoregressive
   draft proposal steps in `decode_mtp_batch` by `proposal_steps = route_trace ? (width - 1) :
   max_extent`, skipping `ar_hidden` copy, proposal graph launches, `drafts` D2H transfer, and the
   mid-round `device.synchronize()` when `proposal_steps == 0`.

#### Operator microbenchmarks on Colab G4 (`RTX PRO 6000 Server Edition`)

`K = 2560` BF16 Linear (`ninfer_linear_bench`, cold L2 rotated across weight buffer pool):

| Shape (`[N, K]`) | Consumer | `T` | Baseline (`us`) | Optimized (`us`) | Speedup | Sustained GB/s (% of peak) |
|---|---|---:|---:|---:|---:|---:|
| `[248320, 2560]` | `lm_head` | 4 | 839.68 | **835.58** | 1.005x | 1,521.4 (90.9%) |
| `[248320, 2560]` | `lm_head` | 5 | 1,669.12 | **845.82** | **1.973x** (`-823.3 us`) | 1,506.1 (89.9%) |
| `[248320, 2560]` | `lm_head` | 6 | 1,671.17 | **843.81** | **1.981x** (`-827.4 us`) | 1,510.3 (90.2%) |
| `[248320, 2560]` | `lm_head` | 7 | 1,673.22 | **858.14** | **1.950x** (`-815.1 us`) | 1,485.7 (88.7%) |
| `[248320, 2560]` | `lm_head` | 8 | 1,679.36 | **1,667.07** | 1.007x | 765.3 (45.7%) |
| `[10240, 2560]` | PLE | 5 | 49.18 | **38.91** | **1.264x** (`-10.3 us`) | 1,350.7 (80.7%) |
| `[10240, 2560]` | PLE | 6 | 49.15 | **40.96** | **1.200x** (`-8.2 us`) | 1,283.8 (76.7%) |
| `[2560, 2560]` | `wo` / MTP | 5..7 | 16.38 | **12.29** | **1.333x** (`-4.1 us`) | 1,071.7 (64.0%) |

`sparse_moe` NVFP4-bank (`H = 2560, E = 512, top_k = 10 + 1 shared, I = 640`, per layer and 49-layer sum):

| `T` | Baseline cold (`us`) | Opt cold (`us`) | 49-layer cold delta | Baseline warm (`us`) | Opt warm (`us`) | 49-layer warm delta |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60.38 | **56.29** | **-0.201 ms** (`1.073x`) | 30.40 | **29.50** | -0.044 ms (`1.031x`) |
| 2 | 84.96 | **84.96** | 0.000 ms (`1.000x`) | 42.14 | **41.73** | -0.020 ms (`1.010x`) |
| 3 | 104.38 | **103.39** | -0.049 ms (`1.010x`) | 54.78 | **54.02** | -0.037 ms (`1.014x`) |
| 4 | 123.90 | **113.63** | **-0.503 ms** (`1.090x`) | 71.30 | **66.14** | **-0.253 ms** (`1.078x`) |
| 5 | 133.50 | **132.06** | -0.071 ms (`1.011x`) | 83.14 | **78.66** | **-0.220 ms** (`1.057x`) |
| 6 | 150.56 | **147.42** | -0.154 ms (`1.021x`) | 99.07 | **86.88** | **-0.598 ms** (`1.140x`) |
| 8 | 177.15 | **168.96** | **-0.401 ms** (`1.048x`) | 125.54 | **111.33** | **-0.696 ms** (`1.128x`) |
| 12 | 234.46 | **220.16** | **-0.701 ms** (`1.065x`) | 187.14 | **163.46** | **-1.161 ms** (`1.145x`) |
| 16 | 289.79 | **265.22** | **-1.204 ms** (`1.093x`) | 240.42 | **209.73** | **-1.503 ms** (`1.146x`) |
| 24 | 390.14 | **345.09** | **-2.208 ms** (`1.131x`) | 350.75 | **299.84** | **-2.495 ms** (`1.170x`) |
| 48 | 709.63 | **602.11** | **-5.269 ms** (`1.179x`) | 674.14 | **569.92** | **-5.107 ms** (`1.183x`) |

#### End-to-end `ninfer_bench` on `qwen3_8_flash_next_mixed.ninfer` (Colab G4)

All 21 real-artifact checks in `ninfer_qwen4_exp_engine_real_test`, all 27 cases in
`ninfer_sparse_moe_nvfp4_test`, and `ninfer_linear_bf16_a16_test` pass.

| Concurrency | Workload | Speculation | Baseline (`tok/s`) | Optimized (`tok/s`) | Batch out (`tok/s`, base $\to$ opt) | Gain |
|---:|---|---|---:|---:|---:|---:|
| 1 | `pp512` | `none` | `7,237.41 ± 2.54` | **`7,256.71 ± 12.49`** | — | **+0.27%** |
| 1 | `pp2048` | `none` | `8,933.97 ± 3.58` | **`9,224.07 ± 19.72`** | — | **+3.25%** |
| 1 | `tg128` | `none` (`T=1`) | `132.24 ± 0.03` | **`134.39 ± 0.20`** | `131.80` $\to$ **`133.93`** | **+1.63%** |
| 1 | `tg128` | `mtp` (`draft=3`, `T=4`) | `168.16 ± 0.29` | **`177.26 ± 1.14`** | `164.39` $\to$ **`173.07`** | **+5.41%** |
| 1 | `tg128` | `mtp` (`draft=4`, `T=5`) | `145.71 ± 0.44` | **`170.60 ± 0.19`** | `143.04` $\to$ **`167.03`** | **+17.08%** |
| 1 | `tg128` | `mtp` (`draft=5`, `T=6`) | `148.20 ± 0.34` | **`161.33 ± 0.23`** | `145.69` $\to$ **`158.25`** | **+8.86%** |
| 4 | `tg128` | `none` (`T=4`) | `85.05 ± 0.33` | **`86.78 ± 0.27`** | `328.83` $\to$ **`335.48`** | **+2.02%** |
| 8 | `tg128` | `none` (`T=8`) | `57.11 ± 0.20` | **`58.38 ± 0.16`** | `431.96` $\to$ **`441.71`** | **+2.26%** |
| 4 | `tg128` | `mtp` (`draft=3`, `T=16`) | `82.18 ± 0.32` | **`91.36 ± 0.68`** | `303.45` $\to$ **`336.04`** | **+10.74%** |
| 8 | `tg128` | `mtp` (`draft=3`, `T=32`) | `48.00 ± 0.51` | **`54.69 ± 0.66`** | `341.03` $\to$ **`385.88`** | **+13.15%** |

## Qwen3.8-27B `nvfp4full` against the production profile (2026-09-28)

Candidate: the [`qwen3_8_27b_nvfp4full`](../weight-conversion.md#qwen38-27b-nvfp4full) profile
(recipe adapted from cometkim/ninfer), converted locally with the `broad-v1` activation calibration
and a Q8 DFlash2 companion. Current: the production artifact
`qwen3_8_27b_nvfp4_dflash2.ninfer` (Unsloth mixed NVFP4/FP8). Both arms ran the same build of the
task branch. Clean measurements ran on Colab G4 VMs (RTX PRO 6000 Blackwell Server Edition, driver
580.82, Linux build with CUDA 13.3); the G4 copy of the production weights is
`neroued/Qwen3.8-27B-nvfp4-NInfer` at `f0b43ad4`, whose 1,072 bound objects and Use divisors are
byte-identical to the local production artifact's (only the embedded chat template's line endings
differ). The Colab-converted candidate is object-for-object identical to the local conversion.

### Quality: distribution agreement with BF16

Criterion, written before any artifact was scored on the full corpus: a candidate passes when its
mean KL(BF16 || candidate) is at most 1.25 times production's, its top-1 agreement with BF16 is at
most 1.0 point below production's, and its MTP acceptance is at most 2.0 points below.

`ninfer-perplexity --reference` on `kld-400k-v1` (399,892 scored positions, FP8 KV,
[method](../perplexity.md#distribution-agreement-with-a-reference-model)). The G4 and the
workstation produce identical numbers for the same artifact.

| Profile | Text weights | KL mean | KL p50 | KL p99 | Top-1 | NLL - BF16 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Production `nvfp4` | 18.98 GiB | 0.0611 | 0.00616 | 0.976 | 93.10% | +0.0123 | reference |
| `nvfp4full`, `broad-v1` calibration | 16.03 GiB | 0.0954 (1.56x) | 0.01333 | 1.550 | 90.30% | +0.0208 | fails |
| `nvfp4full`, `cometkim-v1` calibration | 16.03 GiB | 0.0993 (1.63x) | 0.01359 | 1.628 | 90.30% | +0.0174 | fails |
| Variant: NVFP4 on MLP 56-63 only | 18.25 GiB | 0.0668 (1.09x) | 0.00823 | 0.999 | 92.29% | +0.0330 | passes |
| Variant: NVFP4 on MLP 56-63 and attention | 17.8 GiB | 0.0739 (1.21x) | 0.00972 | 1.131 | 91.74% | +0.0439 | fails (top-1) |
| Variant: NVFP4 on GDN layers 8-55 only | 17.43 GiB | 0.0759 (1.24x) | 0.00806 | 1.256 | 92.03% | +0.0105 | fails (top-1 by 0.07) |

The variants keep everything else of the production allocation (imported FP8), take the Q8
vocabulary endpoints and BF16-checkpoint norms of `nvfp4full`, and were made with recipe overrides.
Per domain, `nvfp4full` (`broad-v1`) roughly doubles mean KL on C++ code, the Belebele languages and
English prose (2.0-2.1x) and raises it least on UltraChat (1.35x) and MATH-500 (1.40x); top-1
agreement drops 1.2 (MATH-500) to 5.0 (UltraChat) points per domain.

Attribution on an 18-sequence development subset (69,144 positions; production 0.0721 mean KL,
92.98% top-1): the Q8 endpoints and exact norms alone improve on production (0.0636, 93.24%); NVFP4
on GDN alone gives 0.0975 and 91.58%, on MLP 56-63 alone 0.0708 and 92.08%, on attention alone
0.0699 and 92.62%. Keeping every locally encoded site except MLP gate/up at A16 (weight-only NVFP4;
the fused SwiGLU has no A16 route beyond 16 tokens) gives 0.0849 and 91.48% against the full
profile's 0.1006 and 90.55%: activation quantization accounts for about half of the KL increase and
two fifths of the top-1 loss, weight rounding for the rest. The calibration corpus changes little:
`broad-v1` lowers mean KL 4% against `cometkim-v1`.

### MTP acceptance

24 prompts (MATH-500 rows 0-11 and UltraChat `test_gen` rows 0-11), thinking on, temperature 0,
512 output tokens, one request at a time, production flags with MTP5 and the proposal head. The G4
and workstation runs of the same artifact generated identical tokens; the variants ran on the workstation.

| Profile | Completion tokens | Acceptance | Tokens per round | Accepted per draft position |
|---|---:|---:|---:|---|
| Production | 9,825 | 43.3% | 3.16 | 2342 / 1671 / 1177 / 870 / 647 |
| `nvfp4full`, `broad-v1` | 9,639 | 45.3% | 3.25 | 2270 / 1657 / 1197 / 885 / 674 |
| `nvfp4full`, `cometkim-v1` | 9,754 | 45.1% | 3.25 | 2272 / 1664 / 1213 / 911 / 695 |
| Variant: MLP 56-63 only | 9,670 | 45.2% | 3.25 | 2296 / 1649 / 1197 / 885 / 670 |
| Variant: GDN layers 8-55 only | 9,728 | 43.9% | 3.19 | 2347 / 1641 / 1177 / 874 / 637 |

No profile's MTP acceptance is lower than production's.

### GPQA-Diamond, paired (supporting evidence)

Production and `nvfp4full` (`broad-v1`) served side by side on one G4 (MTP5, FP8 KV, 8 concurrent
requests each), EvalScope 1.10.0 through `eval/ninfer_eval`, 0-shot rule scoring, thinking on with
`reasoning_effort: low`, temperature 1.0, top_p 0.95, top_k 20, 16,384 output tokens, one seed per
VM. The low effort and output bound keep a seed inside a Colab VM's lifetime; they lower both arms'
scores, so these are paired comparisons, not published-style GPQA numbers.

| Seed | Paired questions | Production | `nvfp4full` | Only production correct | Only `nvfp4full` correct | Difference |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 197 | 78.68% | 78.17% | 14 | 13 | -0.51 pts |
| 2 (VM reclaimed mid-run) | 61 | 88.52% | 90.91%* | 2 | 3 | +1.64 pts |
| 3 | 197 | 82.23% | 81.73% | 11 | 10 | -0.51 pts |
| Pooled | 455 answers | | | 27 | 26 | -0.22 pts, 95% CI [-3.52, +3.10] |

\* Over its 66 answered questions; the difference uses the 61 both arms answered. One question per
complete seed returned no scored answer. The interval is a question-level bootstrap over the pooled
paired answers.

The paired difference is inside the noise; GPQA at this size cannot resolve the token-level shift
the KL gate measures.

### Speed and memory

`tools/bench/serve_ab_probe.py`: a fresh `ninfer-serve` per arm and round with the production flags
except the KV capacity (`--max-context 131072 --kv-capacity 131072 --max-concurrency 8
--prefill-chunk 2048 --kv-dtype fp8 --vision --spec mtp --draft-tokens 5 --lm-head-draft
--desktop-reserve-gib 6`), alternating arm order; per arm and round one warmup, five cold
7,680-token prefills (a `long_64k_independent` prefix trimmed to exactly 7,680 prompt tokens, a
fresh salt per request, read-only cache, one output token) and five greedy 256-token counting
decodes (thinking off). Times are the server's request-log timings; decode excludes the first token.
Weights are the loaded weight arena (Text, MTP, Vision and proposal head).

| Machine | Arm | Samples | 7,680-token prefill ms, median [min-max] | Decode tok/s, median [min-max] | MTP acceptance | Weights | Device free |
|---|---|---:|---:|---:|---:|---:|---:|
| G4, 5 rounds | production | 25 | 574.5 [571.4-576.7] | 226.9 [226.8-227.1] | 67.6% | 20.00 GiB | 66.84 GiB |
| G4, 5 rounds | `nvfp4full` | 25 | 444.6 [444.2-445.1] | 248.4 [248.2-248.5] | 66.1% | 17.05 GiB | 69.79 GiB |
| G4, 5 rounds | NVFP4 on MLP 56-63 only | 25 | 537.8 [535.4-540.0] | 233.6 [233.5-233.8] | 67.6% | 19.28 GiB | 67.56 GiB |
| Workstation, 2 rounds | production | 10 | 651.4 [642.3-660.9] | 233.9 [231.0-236.5] | 67.6% | 20.00 GiB | 12.95 GiB |
| Workstation, 2 rounds | `nvfp4full` | 10 | 483.2 [476.5-487.3] | 264.3 [263.6-269.4] | 69.1% | 17.05 GiB | 15.90 GiB |

The G4 `nvfp4full` arm used the `cometkim-v1` conversion (same weights, different activation
divisors); the workstation arm the `broad-v1` one. The workstation rounds ran on Windows with driver 616.92.
`nvfp4full` prefills 22.6% (G4) and 25.8% (workstation) faster and decodes 9.5% and 13.0% faster, with 2.95
GiB more free device memory.

### RTX 5090 projection

The engine's own sizing on a G4, with the desktop reserve raised by the capacity difference so that
it sees what a 32,607 MiB RTX 5090 with a 1 GiB desktop reserve leaves (`--desktop-reserve-mib
66304`), `--kv-capacity auto`, FP8 KV, 4 concurrent requests. "Contexts" is the automatic KV capacity
divided by the context length; "free" is the emulated 5090's free memory after startup.

| Profile | Context | Configuration | Weights | Automatic KV tokens | Contexts | Free |
|---|---:|---|---:|---:|---:|---:|
| Production | 65,536 | MTP, Vision | 20.00 GiB | 192,960 | 2.94 | 2.29 GiB |
| Production | 65,536 | DFlash2, Vision | 21.33 GiB | 97,664 | 1.49 | 3.80 GiB |
| Production | 131,072 | MTP, Vision | 20.00 GiB | 192,960 | 1.47 | 2.29 GiB |
| Production | 131,072 | DFlash2, with or without Vision | - | does not start | - | - |
| `nvfp4full` | 65,536 | MTP, Vision | 17.05 GiB | 262,144 (4 x 65,536 cap) | 4.00 | 2.98 GiB |
| `nvfp4full` | 65,536 | DFlash2, Vision | 18.37 GiB | 193,600 | 2.95 | 3.80 GiB |
| `nvfp4full` | 131,072 | MTP, Vision | 17.05 GiB | 283,264 | 2.16 | 2.29 GiB |
| `nvfp4full` | 131,072 | DFlash2, Vision | 18.37 GiB | 193,600 | 1.48 | 3.80 GiB |
| MLP 56-63 only | 65,536 | MTP, Vision | 19.28 GiB | 215,104 | 3.28 | 2.29 GiB |
| MLP 56-63 only | 131,072 | DFlash2, Vision | - | does not start | - | - |

The projection does not model a
consumer card's WDDM or CUDA-context differences.

## Upstream `d44ab584` merge against the previous release build (2026-09-29, Colab G4)

All measurements in this section ran on Colab G4 VMs (RTX PRO 6000 Blackwell Server Edition,
Linux, CUDA 13.3), not on the workstation. Each arm is a Linux build of the fork: the previous
release build, source `28c40898` (`2026.09.29-v3port.3`), the merge `183cdca6` (upstream `d44ab584` merged
in `d29866c9`, plus the MSVC-only descriptor alignment that leaves Linux code unchanged), and
variants built on the VM by merging an intermediate upstream commit into `28c40898` or reverting
commits from `183cdca6`. The weights are the production artifact from
`neroued/Qwen3.8-27B-nvfp4-NInfer@f0b43ad4`, object-identical to the workstation's copy.

The harness (`vm_ab.py`, built on `tools/bench/serve_ab_probe.py`) starts a fresh `ninfer-serve` per
arm and round and alternates the arm order each round. Per arm and round: one warmup of each kind,
five cold 7,680-token prefills (a `long_64k_independent` prefix trimmed to exactly 7,680 prompt
tokens, a fresh salt per request, read-only cache, one output token), five greedy 256-token
counting decodes (thinking off), and long-context requests (the first 262,000 characters of the same
fixture plus a counting instruction: 61,625 prompt tokens, fresh salt, 128 greedy output tokens).
Times are the server's request-log timings; decode excludes the first token. Production flags:
`--max-context 131072 --kv-capacity 524288 --max-concurrency 8 --prefill-chunk 2048 --kv-dtype fp8
--vision --spec mtp --draft-tokens 5 --lm-head-draft --desktop-reserve-gib 6`.

### Merge against the previous release build (6 rounds, 30 short and 18 long samples per arm)

| Arm | 7,680-token prefill ms, median [min–max] | 256-token decode tok/s | MTP acceptance | 61,625-token prefill ms | 61,625-token context decode tok/s |
|---|---:|---:|---:|---:|---:|
| previous release `28c40898` | 585.8 [578.9–588.3] | 226.8 [226.6–227.0] | 67.6% | 7,264.8 [7,226.7–7,273.2] | 272.8 [206.8–272.9] |
| merge `183cdca6` | 524.9 [518.1–526.7] | 217.7 [217.4–217.9] | 69.1% | 5,834.9 [5,738.7–5,843.9] | 261.7 [191.4–261.9] |

The merge prefills 10.4% faster at 7,680 tokens and 19.7% faster at 61,625 tokens, and decodes 4.0%
slower at short context and 4.1% slower at long context (median). Device free memory after startup
is identical to the byte in both arms (53.99 GiB): at `--prefill-chunk 2048` the larger split-KV
prefill workspace of `7f6aafed` does not change the allocation. (The `prefix_real` attention
scenario, a different configuration, reports a workspace peak of 255 MB for FP8 and K8V4 KV
against 130 MB for BF16, INT8 and NVFP4.) Long-context decode samples fall into modes set by the
MTP acceptance of each salted request (the low values in every arm are requests with about 65%
acceptance instead of 95–99%), so the long-context medians carry the comparison, not the ranges.

### Attribution (4 rounds, 20 short samples per arm)

| Arm | 7,680-token prefill ms | 256-token decode tok/s |
|---|---:|---:|
| previous release `28c40898` | 585.7 [572.2–587.2] | 226.8 [226.5–227.0] |
| `28c40898` + upstream through `a012e2bc` (causal attention series) | 585.5 [577.7–587.2] | 230.1 [229.8–230.2] |
| `28c40898` + upstream through `40bfe7dc` (plus the FP8 Linear series) | 518.4 [516.4–519.9] | 226.6 [226.4–226.8] |
| merge without `84cf93e4` and `1cfdb4d6` | 525.7 [523.4–527.1] | 230.5 [230.4–230.8] |
| merge | 525.4 [523.6–526.8] | 217.8 [217.5–217.9] |

A second VM separated the two codec commits (4 rounds, 20 samples per arm):

| Arm | 7,680-token prefill ms | 256-token decode tok/s | 61,625-token prefill ms |
|---|---:|---:|---:|
| previous release `28c40898` | 587.9 [582.7–588.9] | 226.9 [226.4–227.1] | 7,277.8 |
| merge | 526.4 [524.8–527.3] | 217.7 [217.3–217.8] | 5,850.3 |
| merge without `1cfdb4d6` (native NVFP4 A16 decoding) | 526.2 [524.6–527.2] | 230.9 [230.8–231.1] | 5,857.8 |
| merge without `84cf93e4` (native FP8-to-BF16 conversion) | 526.2 [524.5–527.2] | 217.5 [217.4–217.7] | 5,854.2 |
| merge without both | 526.0 [524.4–527.1] | 230.5 [230.1–230.8] | 5,853.1 |

- The causal attention series speeds up decode by 1.5% and leaves prefill unchanged at these
  lengths. The FP8 Linear series brings the 7,680-token prefill gain (−11.5%) and costs about
  1.5% of decode. Split-KV FP8 prefill (`7f6aafed`) brings most of the long-context prefill gain
  (6,735 ms without it, 5,835 ms with it).
- The native NVFP4 A16 decoding of `1cfdb4d6` alone costs 5.7% of decode and nothing on prefill.
  The fork line reverts it (`5482fd99`); the tip is code-identical on Linux to the "merge without
  `1cfdb4d6`" arm: **prefill −10.5% at 7,680 tokens and −19.5% at 61,625 tokens, decode +1.8%**
  against the previous release build, and 276.2 against 272.7 tok/s at 61,625 tokens of context in
  matched high-acceptance samples. `84cf93e4` is neutral and stays.
- Both codec paths are exact: System One on a build without either codec gives the same answers
  and probabilities as the merge on all 390 questions of a synthetic System One set.

### `nvfp4full` configuration (6 rounds, 30 short and 18 long samples per arm)

The `nvfp4full` profile (converted on the G4 with the `workstation` recipe and the committed
`broad-v1` calibration; 17.05 GiB of weights), NVFP4 KV, MTP3. Flags: `--max-context 65536
--kv-capacity 262144 --kv-dtype nvfp4 --spec mtp --draft-tokens 3`, with the others as above.
`--max-concurrency 8` and `--lm-head-draft` are assumptions, and the G4 is not an RTX 5090. The long-context request is 240,000 characters (56,449
prompt tokens) to fit the 65,536-token context.

| Arm | 7,680-token prefill ms | 256-token decode tok/s | MTP acceptance | 56,449-token prefill ms | Device free |
|---|---:|---:|---:|---:|---:|
| previous release `28c40898` | 456.8 [454.4–457.2] | 232.6 [232.3–233.1] | 85.9% | 6,710.1 | 69.33 GiB |
| merge | 456.7 [453.4–457.2] | 232.2 [231.7–232.6] | 85.9% | 6,710.1 | 69.33 GiB |
| merge without both codec commits | 456.8 [455.0–457.4] | 231.9 [231.6–232.1] | 85.9% | 6,709.9 | 69.33 GiB |

The merge is neutral here: `nvfp4full` runs almost no FP8 Linear, split-KV prefill covers FP8 and
K8V4 KV only, and the codec revert changes nothing in this configuration. Device memory is
identical to the byte. At matched full acceptance, long-context decode is 241.1–241.6 tok/s in
every arm.

## Upstream `e31bc99b` merge against the previous release build (2026-09-28)

Measured on the RTX PRO 6000 Blackwell (driver 616.92). Arms: the previous release build
`2026.09.28-v3port.1` (source `e92c2078`) and the
`workstation` build at `267a201a` (upstream `e31bc99b` merged, with the fork's follow-ups), both
with the v3 production artifact and blocking CUDA sync. Each arm is a fresh `ninfer-serve` with the
production flags except the KV capacity: `--max-context 131072 --kv-capacity 131072
--max-concurrency 8 --prefill-chunk 2048 --kv-dtype fp8 --vision --spec mtp --draft-tokens 5
--lm-head-draft --desktop-reserve-gib 6`. The probe is the one of the next section (one warmup,
five cold 7,680-token prefills, five greedy 256-token MTP decodes per arm and round). Three sets of
four rounds alternate the arm order (ABBA). A round is clean when no other engine request
completed on the GPU during its window; such traffic reached six of the 24 rounds.

| Rounds | Arm | Rounds | 7,680-token prefill ms, median [min–max] | Decode tok/s, median [min–max] | MTP acceptance |
|---|---|---:|---:|---:|---:|
| All clean | release | 9 | 689.7 [661.0–794.0] | 148.5 [141.8–151.7] | 36.4–37.0% |
| All clean | merged | 9 | 663.4 [651.1–694.0] | 149.1 [139.5–152.6] | 36.5–37.0% |
| Set 1 (all clean) | release | 4 | 689.2 [661.0–794.0] | 148.3 [143.7–151.6] | 36.6–37.0% |
| Set 1 (all clean) | merged | 4 | 666.5 [651.1–694.0] | 145.7 [139.5–151.9] | 36.6–37.0% |
| Sets 2–3, clean | release | 5 | 689.7 [673.4–710.6] | 148.7 [141.8–151.7] | 36.4–37.0% |
| Sets 2–3, clean | merged | 5 | 663.2 [654.1–675.8] | 150.8 [148.2–152.6] | 36.5–36.9% |
| With other traffic | release | 3 | 698.2 [681.4–703.7] | 149.5 [44.4–151.1] | 36.7–36.9% |
| With other traffic | merged | 3 | 1042.7 [672.3–3754.1] | 149.7 [28.0–152.5] | 36.5–36.7% |

Every sample processed exactly 7,680 prompt tokens or produced 256 completion tokens. The engine's
CPU use during decode was 0.02–0.05 core in both arms.

- **Prefill.** The merged build prefills the probe 3.8% faster over the clean rounds (663.4 vs
  689.7 ms; a permutation test on the medians gives p < 0.001), and is faster in 8 of the 9 clean
  round pairs. The upstream changes on this path are the two-stage GDN chunked kernels
  (`0784e76f`) and the NVFP4 and FP8 template routes (`fc3993d8`, `5d08cba8`); the gain was not
  attributed further.
- **Decode.** Equal within the measurement: 149.1 vs 148.5 tok/s over the clean rounds (p = 0.35).
  The first set alone was 1.8% slower (145.7 vs 148.3 tok/s, lower in 3 of 4 rounds); the next two
  sets were 1.4% faster (150.8 vs 148.7). A kernel trace of six 256-token decodes per arm (Nsight
  Systems, CUDA graphs traced per node, same flags) favours the merge: GPU kernel time fell from
  10,133 to 9,928 ms (−2.0%) and the wall time from 10.81 to 10.56 s. Every rewritten Linear
  family is faster, the largest being the FP8 A16 projections (the sliced-K MMA takes 3,023 ms
  against 3,098 ms for the former K-split MMA and SIMT kernels). The GDN replay kernels took 7 ms
  more (per launch, `recurrent_fold` +4% and `recurrent_record` +1%).
- **Other traffic.** Six rounds overlapped other engine requests (1–4 each). They spread both
  arms' samples (prefill up to 3.75 s, decode down to 28 tok/s) and are excluded from the
  comparison above.

## v3 port against the previous release build (2026-09-28)

Measured on the RTX PRO 6000 Blackwell (driver 616.92, 600 W limit, ECC on), with other GPU
applications paused and idle. Each arm is a fresh `ninfer-serve` with the production flags: `--max-context 131072 --kv-capacity 524288 --max-concurrency 8
--prefill-chunk 2048 --kv-dtype fp8 --vision --spec mtp --draft-tokens 5 --lm-head-draft
--desktop-reserve-gib 6`. Two rounds alternate the four arms. Per arm and round: one warmup, five
cold 7,680-token prefills (the `long_niah_8k` fixture trimmed to exactly 7,680 prompt tokens, a
fresh salt per request, read-only cache, one output token) and five greedy 256-token decodes
(counting prompt, thinking off). Prefill and decode times are the server's own request-log
timings; decode tok/s excludes the first token. CPU cores are the process's CPU time over the
decode repetitions divided by their wall time. Values are over both rounds (ten samples).

| Arm | Build | 7,680-token prefill ms, median [min–max] | Decode tok/s, median [min–max] | MTP acceptance | CPU cores in decode | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Previous release | pre-v3 fork build, v2 artifact, spin | 683.6 [673.5–696.0] | 153.8 [150.7–154.8] | 36.9% | 0.96 | 0 |
| Port | v3 `27426227`, v3 copy, spin (token-fast W4A4 raster) | 683.4 [664.6–698.2] | 148.4 [132.9–153.0] | 36.6% | 0.96–0.98 | 0 |
| Port, blocking sync | same, `NINFER_CUDA_SYNC=blocking` | 681.0 [670.8–693.9] | 152.9 [149.7–154.0] | 36.8% | 0.03 | 0 |
| Port, weight-fast raster | same, W4A4 TMA grid in weight-fast order | 678.2 [673.7–681.8] | 153.2 [151.8–154.9] | 36.8% | 0.96–0.97 | 0 |

Every arm processed exactly 7,680 prompt tokens and 256 completion tokens. Round-to-round drift is
as large as any arm difference: the production arm's prefill median moved from 676.5 to 694.3 ms
between rounds, and the token-fast and weight-fast ordering of prefill reversed between rounds
(674.0 vs 677.1 ms, then 689.4 vs 678.4 ms).

- **Parity.** The v3 port prefills the probe in the same time as the previous release build (683.4 vs
  683.6 ms). Its decode medians are 152.9–153.2 tok/s in the blocking and weight-fast arms, whose
  decode path is the port's own (a single token tile orders identically under both rasters), against
  153.8 for the previous release build. The token-fast spin arm's lower median comes from slow samples (132.9 tok/s
  in round one, 141.6–149.9 in round two), not from a code difference.
- **W4A4 raster (P1).** Weight-fast against the v3 default token-fast: −0.8% prefill median, inside
  the noise and with inconsistent sign across rounds. The fork's 2026-09-10 regression (741.4 to
  749.9 ms, a different configuration) does not reproduce on v3, which also carries upstream's
  tiled activation-scale fetch. v3 keeps upstream's unconditional token-fast raster.
- **Blocking CUDA sync.** Prefill and decode are unchanged within noise, and the engine's CPU use
  during decode falls from about 0.96 core to 0.03. This is data only; the default stays spin.

## NVFP4 W4A4 prefill schedule (RTX 5090 record)

On the fork's pre-v3 engine, the desktop RTX 5090 selected token-fast CTA rasterization and one
activation-scale TMA fetch per K-tile pair for NVFP4 Linear and LinearSwiGLU, while the RTX PRO
6000 kept weight-fast rasterization and per-tile scale fetches: the combined change had regressed
its measured 7,680-token prefill from 741.4 to 749.9 ms. The v3 base makes token-fast rasterization
unconditional (upstream `ee9d5192`) and fetches activation scales one tile per TMA request
(`1d8587bc`); re-measured on v3 in the section above, the RTX PRO 6000 shows no difference between
the two rasters, so v3 keeps token-fast on every device.

[Issue #22](https://github.com/igorls/ninfer/issues/22#issuecomment-5741594802) and
its [raw reports and reproduction scripts](https://gist.github.com/patrickscd/a1f67f1b693962d6cd6a826748cc24a3)
record the September 19, 2026 RTX 5090 A/B: baseline `5e4a66d0` versus that baseline
plus the two-file patch from `1acfff7d`. Five alternating fresh-process pairs per
mode, one discarded warmup per prompt, and 256 timed decode tokens used
Qwen3.8-27B NVFP4, 32,768 context/KV capacity, FP8 KV, 1,024-token prefill chunks,
CUDA Graphs, disabled prefix reuse, and a 2 GiB desktop reserve. Windows Ninja
Release used nvcc 13.3.33, MSVC 14.50.35503, driver 616.92 and a 480 W power limit.
Desktop applications remained open.

| Prompt tokens | Prefill gain, MTP0 | Prefill gain, MTP3 |
|---:|---:|---:|
| 512 | 4.13% | 4.35% |
| 4,096 | 5.83% | 5.21% |
| 8,192 | 5.83% | 5.72% |
| 16,384 | 5.12% | 5.24% |

Mean decode differences ranged from -0.31% to +0.26%. The submitted Linear A4
and LinearSwiGLU numerical checks passed for both arms; a fixed greedy 512-token
prompt produced identical text and token IDs across arms in each speculation mode.
These gains apply to the measured workload, not all chunk sizes or other GPUs.
The optional 35B MoE cache-hint measurement was waived because the contributor
does not run that artifact.

## Qwen3.8-27B DFlash2 on RTX PRO 6000

Native Windows qualification on September 7–8, 2026 uses the RTX PRO 6000 Blackwell 96 GB,
MSVC 19.51, CUDA 13.3.33 and `sm_120a`. The target is the existing Qwen3.8-27B NVFP4 artifact
with every base payload preserved, extended with the
[incoai DFlash2 companion](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).
v3 carries upstream's DFlash2 integration; see [DFlash](../maintainer/dflash.md) and
[weight conversion](../weight-conversion.md).

The matched serving campaign uses one final Release executable, FP8 KV, CUDA graphs, capacity
eight, a 32,768-token context limit and KV pool, 2,048-token prefill chunks, and no prefix reuse
or Vision allocation. Each process receives a 256-token warmup before two repetitions. The
Python and translation fixtures use non-thinking mode; the AIME fixture uses `xhigh` reasoning.
Sampling is greedy with no presence/frequency penalty and a 1,024-token output budget. Values
are committed output tokens divided by complete client wall time, including prefill. At eight
active requests, the numerator sums the wave and the denominator is its makespan. This is not
a steady-state decode-only measurement. Naturally completed translations remain valid samples.

| Active requests | Workload | Ordinary tok/s | MTP5 tok/s | DFlash2 K7 tok/s |
|---:|---|---:|---:|---:|
| 1 | Python | 64.7 | 183.7 | **195.6** |
| 1 | Translation | 64.5 | 169.0 | **175.7** |
| 1 | Mathematics reasoning | 65.1 | 159.4 | **187.0** |
| 8 | Python | 425.3 | **1,016.3** | 987.4 |
| 8 | Translation | 389.5 | **896.5** | 821.7 |
| 8 | Mathematics reasoning | 423.2 | 827.5 | **839.3** |

These are two-repetition means, not confidence intervals. DFlash2 improves the single-request
wall rate by 4–17% over MTP5 in these cases, and by 2.7–3.0x over ordinary decoding. At eight
requests, MTP5 leads on Python and translation; the mathematics difference is small. Start with
`--spec dflash2 --draft-tokens 7 --lm-head-draft` for interactive decode, and MTP5 with the
optimized head for concurrent Python/translation throughput. Backend selection remains fixed
at Engine startup; these observations do not establish a universal winner at other contexts.

Strict JSON reaches 64.0 / 61.2 / 61.9 tok/s with ordinary / MTP5 / DFlash2 at one active request,
and 383.8 / 374.9 / 377.5 aggregate tok/s at eight. Every result passes the schema validator;
the single-request JSON text is identical across the three modes. In a separate paired
capacity-one experiment, replacing padded zero-draft verification with the width-one target
route improved DFlash2 JSON from 52.9 to 63.0 tok/s, about 19%, without a clear unconstrained
throughput regression. Backend state maintenance still has a small cost.

For the 7,680-token long-context execution probe, mean prefill / server TTFT is 764.8 / 770.0 ms
with ordinary decoding, 811.6 / 816.5 ms with MTP5, and 812.6 / 817.6 ms with DFlash2. DFlash2
does not improve prefill in this comparison; its benefit is generated-token decode.

| Startup mode, capacity eight | Materialized weights GiB | Runtime reservation GiB |
|---|---:|---:|
| Ordinary | 18.976 | 2.578 |
| MTP5, optimized head | 19.729 | 3.390 |
| DFlash2 K7, optimized head | 21.383 | 6.128 |

The runtime reservation includes the KV pool, state/workspace and unallocated CUDA-graph
headroom. These values describe this 32K configuration; they are not measured peak process VRAM.

The fixtures are `scenario_code_python`, `scenario_translation_markdown`, and
`long_decode_aime26_15` under `examples/cli/messages/`. A separate strict JSON-schema case asks
for twelve job-runner implementation steps and is independently validated. The `long_niah_8k`
fixture exercises the longer attention path; its short answer and explicit answer in the prompt
make it an execution/TTFT probe, not retrieval-quality evidence.

An earlier capacity-one sweep tested draft counts 2, 3, 5, 7, 11 and 15 and both proposal-head
routes. K=7 with the optimized head gave the best observed DFlash2 results for these workloads.
Larger draft blocks did not compensate for their additional verification work. Keep that sweep
separate from the final capacity-eight comparison.

Profiling a K=7, capacity-one native benchmark with 512 prompt tokens and 256 output tokens
shows 2,038 ms of kernel execution inside a 2,131 ms decode range. Of summed kernel time,
89.8% is target verification and 8.5% is drafting plus selection. The largest contributors
are target NVFP4 gate/up (455 ms), fused FP8 GDN input (377 ms), and NVFP4 down (288 ms).
These measurements identify target verification as the next optimization focus; they do not
measure hardware occupancy or bandwidth saturation. A forced A8 GDN input route was slower,
and materialized A16 did not improve its fused baseline; both experiments were reverted.
Nsight Compute counters were unavailable (`ERR_NVGPUCTRPERM`).

Qualification passes the independent numerical Op checks, variable-width sparse acceptance,
graph and eager/full-head execution, K=7/K=15 with eight requests, partial terminal blocks,
cancellation, page/ring boundaries, Host restore, and image/video input. A reproduced concurrent
admission failure now waits for an unfinished StateImage fork to settle; the CPU regression and
repeated real pressure runs pass. MTP5 and DFlash2 K7 each pass all 21 live structured-output
protocol checks. All-constrained batches use width-one target execution while maintaining the
selected backend state; mixed batches retain masked speculative execution.

Actual response text was read manually. Translations retain the required table, code and
identifiers, with prose differences; Python and mathematics hit their output budgets and cannot
establish completed-code or final-answer quality. The JSON plans are valid and relevant to the
request. Greedy text can differ across verification widths because qualified FP8/NVFP4 arithmetic
routes differ. This integration is not advertised as bitwise lossless, and these performance
fixtures do not establish legal-workflow acceptance. The real checkpoint qualification
here is NVFP4; it does not qualify every supported weight profile or production context length.

Local request text, timings and counters were kept under `profiles/bench/dflash2-20260907/final-*`
and the phase breakdown under `profiles/nsys/dflash2-20260907/` on the workstation.

## OrcaRouter NVFP4 integration probe

On 2026-09-12, the fork's v2 `qwen3.8-27b-orcarouter/nvfp4` artifact was exercised
on RTX PRO 6000 Blackwell with ECC enabled, driver 616.92, CUDA 13.3 and a native Windows Release
build. It preserves the pinned OrcaRouter source's BF16 embeddings and output head. These are
initial integration measurements, not a benchmark suite or an Unsloth Studio comparison.

Each mode received the same 169-token Python queue-repair prompt, greedy non-thinking sampling,
neutral penalties and a 1536-token output budget. Startup used four active lanes, a 32K per-request
limit, 64K shared FP8 KV, 2048-token prefill chunks, CUDA graphs and Vision enabled. The timed
coding request ran alone; separate checks exercised two concurrent requests. Responses terminated
naturally and differed in content and length, so elapsed-time ratios are not fixed-output speedups.
Decode rates below use engine-reported decode time and exclude the first output token.

| Backend | Completion tokens | Decode tok/s | Accepted / drafted | Generated tests passing |
|---|---:|---:|---:|---:|
| Ordinary | 1296 | 70.8 | — | 1/2 |
| MTP K5, optimized head | 1465 | 196.0 | 1068/1985 (53.8%) | 2/2 |
| DFlash2 K7, optimized head | 1310 | 208.8 | 975/2338 (41.7%) | 2/2 |
| DFlash2 K7, full BF16 head | 1295 | 206.4 | 975/2240 (43.5%) | 1/2 |

Actual answers were reviewed and their Python unittest examples executed with Python 3.14. The
ordinary response incorrectly calls `Task.exception()` expecting a returned `CancelledError`;
that method raises it. The full-head DFlash2 response references a nonexistent public
`Queue.unfinished_tasks` attribute. The optimized DFlash2 response's own tests pass, but its
worker re-raises a job failure and dies, so remaining queued jobs can still make `join()` hang.
Its passing tests therefore do not establish a successful production repair. These observations
are too small a sample to rank model quality or attribute errors to speculation.

All four modes passed ordinary Chat Completions, constrained JSON Schema,
low-thinking output and two-request concurrency checks. Named tool calls also passed in a
build that included a separate, pending forced-tool implementation; that observation
does not qualify forced-tool support in the standalone OrcaRouter change. The ordinary-decoding route
also correctly read a synthetic image's counts/shapes, streamed SSE through `[DONE]`, and reused
2764 tokens through a Responses `previous_response_id` continuation. Source-specific tokenizer
checks cover 17 independent reference cases; BF16 Linear and LinearTopK pass their independent
numerical oracles, including the existing FP8 top-k regression. These establish integration,
not long-horizon coding quality. The launcher defaults this derivative to ordinary decoding and
exposes both speculative backends for deliberate testing.

## Qwen4-35B-A3B runtime MTP shortlist

On 2026-12-04, a Windows CUDA 13.3 Release build served the NVFP4 checkpoint with resident PLE
and FP8 KV on one shared 96 GB RTX PRO 6000 Blackwell. Each configuration started a fresh server,
warmed it once, and ran four prompts twice in the same order over loopback Chat Completions.
The prompts requested Python topological sort, JSON meeting records, a Portuguese explanation of
deadlines, and a Chinese explanation of lunar phases. Requests used temperature zero, seed 42,
thinking off, read-only prefix caching, a 128-token output cap and concurrency one. The context
limit was 8,192 with 4 GiB of device context, 512 MiB of Host cache and an 8 GiB desktop reserve.

Each cell gives the harmonic mean of eight engine decode rates (tok/s) and total accepted draft
tokens divided by total proposed tokens. The prefix experiment used the lowest 28,672 ordinary
token IDs. The frequency experiment selected the same number from the converter's training
counts. Both added 33 framing IDs and up to 4,063 IDs from request history and verified against
the full target head. The two experiments also differed in eviction when the history tail filled.

| Draft tokens | Full head | 32K prefix | 32K frequency |
|---:|---:|---:|---:|
| 2 | 264.1 / 58.2% | 275.3 / 44.6% | 254.5 / 50.9% |
| 3 | 252.0 / 45.4% | 282.5 / 32.9% | 228.9 / 35.7% |
| 4 | 240.9 / 35.1% | 257.7 / 24.8% | 215.6 / 27.4% |
| 6 | 175.8 / 23.9% | 193.1 / 15.8% | 201.0 / 17.6% |

Prefix K3 led this fixed-budget mix. At K2 the prefix moved Chinese from 273.3 to 231.5 tok/s,
while the frequency set reached 273.5. At K3 the frequency set moved Portuguese from 227.0 to
179.0 tok/s. All shortlist depths reduced acceptance. The arms ran sequentially on a shared
desktop. Responses differed across heads and verification widths, so these rates do not predict
elapsed time to finish a naturally terminating task.

A separate Nsight Systems capture of a single 96-token coding request at frequency K3 recorded
306 ms summed graph-kernel time. NVFP4 routed gate and down kernels accounted for 12.1% and
10.2% respectively. The BF16 indexed gather accounted for 3.5%. The per-round candidate-tail
uploads took 0.15 ms in total. These percentages describe that request and kernel-time
denominator. The current measurements cover the Windows PRO 6000 NVFP4 route.

The target-only quick perplexity run used the Git LF corpus, a 4,096-token window and a
2,048-token stride. It scored 261,161 tokens at PPL 4.771692 (Chinese reference 5.819269,
English long form 7.956031, English reference 6.649847, code 1.669940). The earlier NVFP4
overall reference was 4.774239. Reading the same checkout with stale CRLF line endings
produced 261,217 scored tokens and PPL 5.353331. Scoring uses the full target and leaves
draft acceptance and generated-task quality to the separate generation measurements.

Two 500-request HTTP runs exercised branched shared-prefix reclamation. Each completed all
requests, reused 1,026 tokens on 499 and reclaimed 924 checkpoints with a 24 GiB device context
pool and 3 GiB Host cache. On the pushed baseline, the 314 logged queue waits had a 347 ms p95
and a 581 ms maximum. With the selected-victim release calculation, the corresponding values
were 382 and 521 ms. The last 100 client requests had p95 latencies of 481 and 522 ms. In a
separate direct measurement with 256 checkpoint handles sharing two state images, a one-victim
quote fell from 30.5 to 0.7 microseconds and a three-victim quote from 35.5 to 3.7 microseconds
(alternating calls, 60 measured per implementation). The local saving did not lower end-to-end
p95 in these runs.

At draft depth 3, 1,800 four-token verification gate calls accounted for 35.95 ms and the
matching down calls for 31.14 ms in the 96-token capture. Four separate 128-token requests
produced 252 full-width verification rounds. Across their 40 layers, 322,560 token-to-expert
assignments selected 192,960 distinct experts counted per layer and round. This gives a 40.2%
upper bound on repeated weight-tile loads that grouping could remove at that width.

Two experimental BF16 tensor-core gates that processed one assignment per tile were slower
than the vector gate at every tested token count (1, 3, 4, 6 and 8), even with sampled
normalized FP64 errors below 2e-7. A follow-up gave the tensor-core tile multiple tokens
known to share all eight experts and excluded grouping costs. At four tokens it still took
25.26 versus 17.23 microseconds. At eight it took 25.31 versus 28.67 microseconds. These are
median gate-only timings from 12 alternating launches with 192 MiB of cache eviction requested
before each launch.

A vector prototype preserved each assignment's A16 accumulation order and shared weight
expansion within a warp. The comparison replayed 48 evenly spaced layer/round routing samples
from each of two real four-prompt traces against synthetic BF16 inputs and packed NVFP4 weights.
Every output matched the existing vector gate bit for bit, including the all-shared and
all-distinct controls. At M=4, four-way reuse cut summed median gate latency by 5.12% and won
40 of 48 samples. The all-shared control rose from 19.17 to 21.22 microseconds. At M=3, the
verification width used by K2, 33.55% of assignments selected a repeated expert. Four-way
reuse increased summed gate latency by 1.56% and won 12 of 48 samples. Two-way reuse saved
1.56% at M=4 and cost 2.75% at M=3. The engine uses the existing vector gate. These results
describe the gate microbenchmark only.

## Qwen4-35B-A3B prompt-copy verification

The Windows CUDA 13.3 Release build used one shared RTX PRO 6000 Blackwell, the resident
Qwen4-35B-A3B NVFP4 checkpoint, FP8 KV, device PLE and batch one. The comparison used the
existing 32K neural proposal head at depth two as its baseline. Two changes went into the
new depth-two route. Exact-width A16 kernels handle the small FP8 output and GDN input
projections, and unconstrained resident decoding submits target sampling in the target
CUDA Graph. Constrained requests can start preparing masks when the draft copy completes.

The optional prompt-copy route runs the neural drafter at up to two positions on a suffix
miss. With `--draft-tokens 7 --lookup-draft 8`, a matching eight-token suffix lets the
target verify up to seven consecutive tokens from the request's own history. It still
computes the full target vocabulary and repairs MTP state from accepted target conditioning.

The output-projection shape is 2,048 × 4,096. With 32 rotating weight banks and captured
launches, the seven widths from two through eight took 7.28–9.92 µs with the selected
four-warp kernels, versus 18.71–24.54 µs previously. All 71,680 BF16 outputs across those
widths matched bit for bit, and sampled rows passed an independent FP64 dot product over
decoded E4M3 weights and FP32 row scales. At three columns, a separate sweep of five
BF16 Tensor Core layouts took 11.93–52.35 µs versus 6.75 µs for the selected kernel.
The 12,288 × 2,048 GDN projection-only controls went from 26.36 to 21.12 µs at three
columns and from 24.97 to 21.16 µs at four. These timings exclude convolution and serving.

Nsight Systems captured the same 96-token coding request at neural depth two on both builds.
The generation range went from 380.95 to 337.48 ms, with 35,453 graph kernels in each trace.
The 1,800 output projections took 29.10 versus 13.95 ms and the 1,350 fused GDN inputs took
30.00 versus 27.91 ms. Total graph kernel time fell from 283.94 to 263.83 ms and graph
launches from 138 to 92. Stream synchronizations increased from 89 to 94. The two largest
gaps around speculative commit together fell from 45.90 to 30.15 ms.

The frozen and new neural-only server also ran four repeats of 128 generated tokens and
one run of 512 per prompt. At 128, code/JSON/Portuguese/Chinese went from
281/299/225/206 to 260/295/202/177 tok/s. At 512, the same workloads went from
271/262/192/206 to 299/319/225/213 tok/s. All twenty fixed-length answers matched byte
for byte. A graph-only intermediate reached 265/268/200/186 tok/s at 128. These shared-GPU
measurements do not establish a neural-only speedup across all output lengths.

### Complete application workloads

Each arm started a fresh server, warmed it once and timed the same 155 structured extraction
requests followed by 75 conversation requests, with natural stops, low reasoning, a 32,768-token
context limit, a 12 GiB device context pool, 1 GiB of host cache and an 8 GiB desktop reserve.
Elapsed seconds include client and server work for the full suites. The decode rates pool
generated tokens after the first over decode time from the individual server requests.

| Arm, in execution order | Extraction (s) | Conversation (s) | Total (s) | Extraction decode (tok/s) | Conversation decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| Frozen depth 2, first run | 303.61 | 44.86 | 348.47 | 270.5 | 239.7 |
| Kernel and graph changes, neural depth 2 | 271.39 | 36.34 | 307.74 | 298.3 | 262.4 |
| Eight-token match, first run | 222.16 | 34.33 | 256.48 | 348.2 | 293.1 |
| Frozen depth 2, repeat | 258.13 | 34.80 | 292.92 | 316.1 | 283.3 |
| Eight-token match, repeat | 222.31 | 36.53 | 258.85 | 350.8 | 274.2 |
| Six-token match | 244.42 | 33.16 | 277.58 | 357.2 | 294.7 |

In the repeat pair, 125 of 155 extraction requests finished sooner, including a largest saving
of 6.83 s and a largest slowdown of 2.67 s. Only 21 of 75 conversation requests finished sooner,
and the largest slowdown there was 0.25 s. Both frozen runs generated about 75.3K extraction
tokens. The two eight-token runs generated 70.4K and 71.0K. End-to-end time reflects both
decode speed and generation length. Startup added 27.4 and 27.7 s to the repeat pair. The
first frozen startup took 37.9 s. The shared desktop's substantial baseline variation limits
speedup attribution for the neural-only arm.

All 230 requests completed naturally in every arm. On 144 scorable extraction labels, the
two frozen runs agreed with 126 and 127. They missed six and five deadlines, had zero late
deadlines, and produced ten false tasks each. The two eight-token runs agreed with 129 and
127, missed four and five, had zero late deadlines, and produced ten and eleven false tasks.
The extraction key is provisional. Both frozen runs passed 367/368 hard, 69/72 soft and 9/9
contrast checks on the conversation suite. Both eight-token runs passed 367/368, 71/72 and 9/9.
The seventh copied token was accepted on 1,233/2,190 attempts in extraction and 1/51 attempts
in conversation during the repeat.

The six-token threshold reached the highest pooled decode rate and the shortest
conversation time, yet the combined suites took 18.73 s longer than the eight-token
repeat. Extraction generated 80,546 tokens, agreed on 127/144 labels, missed seven
deadlines and produced nine false tasks. Its slowest individual request took 14.30 s,
13.47 s longer than the same request on the frozen repeat. It had zero late deadlines and
passed the same conversation checks as the eight-token repeat. Per-request source telemetry,
enabled on this arm, recorded 12,949 accepted copy tokens out of 22,346 offered on 3,193
extraction rounds and 212/712 on 102 conversation rounds. The eight-token threshold gave
the shortest combined completion time in these measurements.

### Fixed-length controls

The following trials used the same kernel and graph build on both sides, with three rotated
requests per workload, seed 42, greedy decoding, thinking off, read-only caching and 8,192
maximum context. Each rate divides all output tokens after the first by summed engine decode
time. The copy and edit prompts used a register of distinct names, parcel IDs and timestamps.

| Workload | Output cap | Neural depth 2 (tok/s) | Eight-token match, depth 7 (tok/s) |
|---|---:|---:|---:|
| Reproduce the register verbatim | 512 | 398.9 | 869.6 |
| Replace one word in every register entry | 256 | 405.3 | 551.8 |
| Python topological sort | 128 | 331.7 | 328.7 |
| JSON meeting records | 128 | 352.1 | 341.7 |
| Portuguese explanation | 128 | 260.6 | 261.7 |
| Chinese explanation | 128 | 233.6 | 236.1 |

Running the neural drafter at depth seven on the same build reached 314.1, 292.1, 205.8,
225.4, 153.5 and 161.5 tok/s in the same workload order. Its verbatim and edited outputs
matched the history-assisted route. For the three verbatim copies, mean client time was
1.69 s at neural depth seven, 1.35 s at neural depth two and 0.65 s with prompt copying.

Both arms reproduced the expected register prefixes exactly on each of the six copy/edit
requests. The copy arm cut verification rounds from 573 to 198 across the three long copies.
The JSON continuations differed in all three runs. Code, Portuguese and Chinese were identical.
Both arms passed the strict-schema check and selected a full-target top-1 token on all 96
reported greedy logprob rows. The 8K single-lane device plan grew by 8.13 MiB and reported host
allocations by 0.16 MiB. The session also budgets its CPU suffix index, 128 KiB per lane at 8K
and 512 KiB at 32K. These measurements cover the Windows PRO 6000 resident route.

A two-lane run completed 63 batched decode steps. Two simultaneous copies and a copy paired
with a coding request reproduced the corresponding isolated answer or exact register prefix.
The adaptive-policy smoke run calibrated widths 1, 3 and 8, then completed constrained,
sampled and greedy requests. The timed comparisons above used the fixed policy.

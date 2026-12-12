# Upstream ports

Updated: November 30, 2026.

This is the living record of how this workstation fork ([igorls/ninfer](https://github.com/igorls/ninfer))
tracks [Neroued/ninfer](https://github.com/Neroued/ninfer): the reviewed upstream point, the fork
features carried onto upstream v3, deliberate divergences, dropped and deferred work, qualification
evidence. **RTX 5090 and RTX PRO 6000 Blackwell are both first-class fork targets;
native Windows remains supported beside Linux.** Preserve the resident-GPU path
when the selected model fits, and assess bounded offload for larger working sets.
Qualification and performance evidence remain specific to each device and route.

## Sync state and method

Sync preserves reviewed upstream ancestry and applies the fork's decisions on top.
It does not require adopting every upstream feature or implementation. Reject or
adapt conflicting changes explicitly, recording their scope and reason here;
do not advance the merge-base without reviewing the incoming work. Native Windows,
both Blackwell targets, resident execution and the fork's product contracts govern
those decisions. A source merge, hardware qualification and release acceptance are
separate states.

### Sync through `22c225b60` (November 30, 2026)

This sync starts at fork merge `7be9f613a` and reviews all 149 upstream commits in
`13ebb92f6..22c225b60` on `sync/upstream-22c225b60`; `workstation` is then merged again through
`ddbff32e5` (System One image assets and Box). Dispositions: 100 take, 47 adapt, 2 defer, none
dropped. No commit is reverted: later upstream work builds on every part the fork rejects, so each
rejection is applied inside the merge and recorded here. Source integration and hardware
qualification stay separate below. Inkling-2-Mini is adopted as a supported model in the same
change, a product change rather than dormant source.

| Incoming work | Fork disposition |
|---|---|
| RTX 5090 Op tuning (23 commits, `2ebf2937d..bea6de86e`) | Carry additive shapes. Production-route changes for the 27B (`dc2a56fb6` 5120x6144 T9-16 to A4, `bc72f8533` PDL-chained NVFP4 quantization, `3fb2bd621`/`0d32c2a61`/`47bfd71a6` GDN tiles and record staging, `83fad4604`/`31a338ebe`/`ca2c80da9` vocabulary routes) are carried for per-GPU A/B. `f918cbdf2` allows shared row views for `RowScale` only; the fork's `RowScaleFp32` keeps its complete-parent guard. `3b7229dad` renames the HC types to `HcBf16*` and keeps the fork's separate `down`/`injection` weights; H=2560 keeps the single-tree norm. MSVC needs 64-byte TMA descriptor alignment (`2ebf2937d`, softcapped MoE `Maps`). |
| Context fixes (`1fdb37160`, `3b76b98c1`, `ebdc67e58`) | Carry. `unsigned __int128` in the retention cost becomes `WideProduct` with new add/subtract helpers. The fork's discovered-prefix gate and readout reuse caps are re-ported onto `prefix_key`/`PrefixQuery`. |
| xgrammar backport (`8e4648129`) | Carry. The fork's 128-byte JSON whitespace bound is unchanged. |
| Concurrency expansion (`54466d120`) | Adapt. The fork keeps its 1..8 lane contract (`kMaximumConcurrency`) and its concurrency clamp on top of upstream's replan. Upstream's row-window top-k planner is not carried; the fork's top-k layout stays canonical and takes the memset-free merge of `22c225b60`. The Op now admits batches above 8, so the fork's fused FP8 k2560 GDN route is bounded to the 8 rows its kernels implement and wider batches materialize. |
| Spark performance (`a107b983a`, `0b346813a`, `72d72df38`) | `a107b983a` deferred: its edits to the shared block-scaled MoE compute kernel do not apply to the fork's kernel generation. The Spark-only dispatch and sharding are inert on `rtx5090`. |
| Docs and benchmarks (`d9ad9dea4`, `0386059d0`, `454b922f6`, `69b54747a`, `5aaa64869`) | Fork references stay the authority; JSONL decode-saturation workloads carried. `5aaa64869` (AGENTS numerical policy on cross-path differences and speculative on/off tokens) is deferred to a maintainer decision because it would relax the fork's invariance contracts. |
| Dynamic speculative verification (14 commits) | Carry the foundation. Fork divergence: the length policy defaults to `fixed` on every entry point; `adaptive` is opt-in (see divergences). |
| ContextBucket attention and flat `DecodeGraphSuite` (14 commits) | Carry. Causal attention keeps the fork's 1,048,576-key envelope: buckets run through M1 and the pooled split redistribution forms its numerator in 64 bits (it overflows 32 bits above K256). Flash-Next adopts `DecodeGraphSuite` (the fork's graph files are removed) and re-attaches the expert route trace. The graph-patch test helper counts kernel parameters without `cudaFuncGetParamCount`, which Linux driver 580 lacks. |
| `grouped_mse` (`2519b6fdc`) | Adapt. `grouped_mse` is the default of the official recipes; `grouped_absmax` stays registered and the fork's `nvfp4full` and OrcaRouter recipes pin it, so re-conversion reproduces their published artifacts and `verify_nvfp4full.py` stays bit-exact. Existing artifacts load unchanged. |
| Packed ragged prefill (26 commits) | Adapt. On Qwen3.5 and Flash-Next, requests that carry readouts (token logprobs, prompt-position logprobs, hidden rows, reasoning features) are exclusive and take the sequential route, which keeps the fork's readouts. Flash-Next prefills one request per step (see divergences). Inkling has only the packed route: it reads generated-token logprobs per sampled slot, and a window holding prompt positions prefills alone. |
| Parallel Op tests (`362a0c562`) | Adapt for the files the fork keeps; the consolidated layout stays deferred. |
| State (`65148de2a`, `a3f439d36`, `ed0dcce75`, `4ad5fe14a`, `35c28b500`) | Carry ReplaySSM (MTP/DFlash2 commit numerics change; upstream's FP64-oracle tests replace the fork's record tests), `linear_state_dtype` (FP32 default) and unified D128 KV. |
| Vocabulary sampling (`afeab9fc9`) | Adapt. Upstream's `vocabulary_candidates` replaces the deleted argmax/sample/accept Ops; the fork's `repetition_penalty` and `prompt_presence` are ported into it with a new exact oracle. The fork's history overlay is superseded by upstream's draft overlay. |
| QSA planner (`676e119c2`, `d01e04bac`, `51e30a8c3`) | Adapt. Upstream's four-head kernels and cost model are taken, but windows of up to 48 queries (8 lanes x 6 columns) keep the one-query plan, restoring the fork's width-independent short-window policy, and launches of 256 queries or more take one plan, restoring prefill chunk invariance (see divergences). The fork's single-query split-values kernel is dropped. |
| Inkling-2-Mini (51 commits) | Take as a product change: registry, startup, recipe, DSpark, `swa_kv_dtype`, frontend, Ops. See below. |

#### Inkling-2-Mini on the fork

Inkling is the fork's third native architecture (`Inkling2ForCausalLM`). The fork ports its own
serving features onto it:

- Token logprobs, `logprob_candidates`, prompt-position logprobs and `/v1/score` (token form and,
  with the frontend's exact content boundary, text form), System One and `/v1/rerank`, which
  read the same softcapped logits the sampler draws from.
- Repetition penalty with prompt membership, the discovered-prefix admission gate and readout
  reuse caps.
- Routed-expert statistics and traces: 48 logical layer visits (24 physical layers, loop passes
  separate), DSpark verification recorded as `MtpVerify`.
- Supervisor: an `inkling2-mini` preset, DSpark with 1..7 drafts and the full head, Host context
  capacity 0, and the sliding-window KV format.

Inkling rejects hidden-row and reasoning-feature readouts and `--yarn-factor`, and answers
System One Box questions HTTP 400: Box reads coordinates one digit token at a time, and o200k
merges digits.

#### Tests

The fork's flat test layout stays; the consolidated upstream layout remains deferred. Upstream
suites for new or changed production Ops are adopted with small fork drivers where their
directory was consolidated upstream (Inkling Ops, sampling and Markov head, ReplaySSM records,
ragged prefix and verify preparation, PLE lookup, FP8 HC mix). Fork suites for deleted Ops
(`argmax`, `sample`, the speculative accept Ops, the old candidate selector) are removed; their
repetition coverage moves to a new exact `vocabulary_candidates` oracle that covers prompt
membership across ranks, grammar masks, draft overlays and poisoned inactive rows. The fork's
stricter criteria are kept: the GDN snapshot cap, the strict top-k identity check and the
all-queries sparse-GQA oracle. Upstream's `prefix_real` sizing replaces the fork's and passes on
the G4.

#### Verification on Windows

Windows 11, MSVC 19.51, CUDA 13.3 (`sm_120a`), Release, Ninja, below-normal priority beside a
serving engine. No GPU test or inference runs on this machine for this sync; GPU work runs on
the G4 below.

- The complete applications/tests build passes; benchmarks are not part of the Windows build
  and are compiled on the G4.
- All 108 CPU CTests pass, plus the serve-layer, Inkling frontend and Supervisor tests added
  or touched after the `workstation` merge.
- Python 3.11 converter tests: 116 pass, 18 CUDA-only skips, 8 subtests.
- MSVC needed: 64-byte alignment for by-value TMA descriptor structs, `WideProduct` for the
  retention cost, `_putenv_s`, a renamed local that collided with the Windows `small` macro, and
  explicit includes in adopted tests. The two dynamic-speculation graph-launch counting checks
  rely on dynamic-linker interposition and run on Linux only, like the existing prefix-real
  instance-failure case.
- After the merge, an MSVC 19.50 build reported the pre-19.51 C2326 alias rejection at three
  launchers that arrived with this sync. They now name the kernel template at the launch, like the
  earlier five:
  - the NVFP4 A4 TMA split-K linear (`nvfp4_a4_tma_split.cuh`);
  - the RTX 5090 BF16 pair sliced launch (`small_launch.cuh`);
  - the sigmoid-route TMA launch (`h2304_e128_k8.cu`).

  MSVC 19.51 already accepted the aliases, and the kernels do not change. Rebuilt on MSVC 19.51,
  the four affected objects have identical SASS and PTX apart from `-lineinfo` line numbers and
  the per-file hash nvcc puts in anonymous-namespace symbol names. MSVC 19.50 itself is not
  qualified here.
- The deployment fixtures of the Inkling-2-Mini loading suite and the Flash-Next real loading
  suite use `std::filesystem::absolute` worker and artifact paths. `validate_deployment` requires
  absolute paths, and `/worker` has no root name on Windows, so the fixtures failed there before
  reaching their checks. The GLM5Next fixture has the same pattern but is not built.

#### G4 qualification (November 30, 2026)

Linux Colab G4: RTX PRO 6000 Blackwell Server Edition (97,887 MiB), driver 580.82.07, CUDA
13.3.73. Full native build of applications, tests and benchmarks at `66da72835`; the test-only
`6b112ae67` and the serve-only `41a571218` were rebuilt and checked on top. Detailed numbers
are in the [performance record](../performance.md#upstream-sync-22c225b60-and-inkling-2-mini-on-colab-g4-2026-11-30).

- All 138 Op suites pass against their independent oracles (the causal attention suite at
  `6b112ae67`), including the restored QSA column invariance in all five KV formats, the GDN
  record and snapshot B=9/B=17 cases, and the 1,048,576-key attention cases with
  `NINFER_LONG_CONTEXT_TESTS=1` (1,218 cases; the four 1,048,576-key BF16 and FP8 decode and
  129-column prefill-tail cases ran and pass). All 116 non-Op suites pass.
- Qwen3.8-27B NVFP4 (published revision `a107ba1b5b06`) real suites: 13 of 15 ordinary and 11 of
  12 with MTP K=3 pass, covering shutdown, idle unload, dynamic speculation, MTP history, prefix
  reuse, terminal publication, agent continuation, preemption, quiescence, fairness, tools,
  scoring and reasoning features. The grammar suite fails in both runs, identically on the fork
  baseline `7be9f613a` (see open questions). The loading suite skips under CTest without an
  explicit artifact argument; run with one, it passes (659 parent objects, 20.4 GB to the
  device, materialized in 1.8 s).
- Inkling-2-Mini frontend, loading (host and GPU) and execution suites pass on both artifacts.
- Inkling-2-Mini fork features, served with vision, DSpark K=7, FP8 KV, expert statistics and a
  request log: 27 of 27 battery checks pass on the fork conversion and 26 of 27 on the published
  artifact, whose Box failure led to the HTTP 400 refusal. Rebuilt at `936955374`, the fork
  conversion answers Box HTTP 400 before any work (the published artifact shares its
  tokenizer), and the 27B still answers Box with the exact half-image box. Idle unload and
  reload pass.
- Qwen3.8-27B with `--yarn-factor 4` starts with a 1,048,576-token context (19.7 GiB weights,
  MTP K=3, vision, FP8 KV) and answers needles at 131,106 and 400,036 prompt tokens, past the
  native 262,144 positions. The same battery passes 24 of 25 there: the 27B's template refuses
  the `minimal` and `high` reasoning efforts with the documented HTTP 400
  `reasoning_effort_not_supported`. Its Box answer matches the half-image target exactly
  (IoU 1.0), the control for the Inkling refusal.

Inkling-2-Mini fork features (both artifacts unless noted):

| Fork feature | Result on the RTX PRO 6000 (G4, Linux) |
|---|---|
| Chat: thinking off and on, all reasoning efforts, streaming | Pass |
| Token logprobs, top logprobs, `logprob_candidates` | Pass; candidate mass sums to 1; one entry per generated token across DSpark multi-token rounds (70 of 70) |
| Prompt-position logprobs | Pass |
| `/v1/score` token form | Pass |
| `/v1/score` text form | Failed first: the frontend reported no content boundary. Fixed (`42463e0f8`); passes on both artifacts |
| Structured output (`json_schema`, strict) | Pass |
| Tool calls, `tool_choice: required` | Pass. With parallel calls allowed the model returned 1, 3 or 6 identical calls across four runs, twice running to the 200-token output limit; with `parallel_tool_calls: false` it returns exactly one call and stops with `tool_calls` |
| Repetition penalty | Pass (greedy output changes) |
| Prefix reuse | Pass: a 4.4K-token shared system prompt is reused by later requests |
| Request body compression (gzip, deflate, zstd; others 415) | Pass |
| System One: single, averaged, escalation | Pass |
| System One image assets | Pass |
| System One Box | Failed first: Box reads coordinates one digit token at a time, but Inkling's o200k tokenizer merges digits, so it returned a degenerate box (fork artifact) or an internal error (upstream artifact). Box is now refused with HTTP 400 on such tokenizers (`41a571218`) |
| Vision chat | Pass |
| `/v1/rerank` | Pass |
| Expert statistics (`/admin/experts`) | Pass: 48 logical layer visits, DSpark verification counted as MTP verify |
| 32 requests through 8 lanes, client cancellations | Pass; cancelled streams end with HTTP 499 and the next request is served |
| Long-context retrieval | Pass: a single-sentence needle at 32K, 131K and 262K prompt tokens is answered on both artifacts. A first wording ("secret code") was refused by the model at 131K and 262K (and at 32K on the upstream artifact); that is model behaviour, not retrieval |
| Idle unload and reload | Pass: unloads after 20 s, admin routes answer 503 while unloaded, the next request reloads (2 loads); run at `bba2e1655` |
| Numerical agreement | See below |
| DSpark acceptance and speed, prefill and decode, sustained load | See performance |
| VRAM | 18.9 GiB of weights (text, vision, DSpark), 1.0 GB workspace, 0.34 GB persistent buffers; `--context-capacity auto` then takes 73.1 GiB of context (about 3.5M KV tokens) and leaves 1.1 GiB free on the 96 GiB card |
| Supervisor preset and rules | Unit tests pass on Windows (DSpark only with 1..7 drafts and the full head, Host context 0, no YaRN, SWA KV format Inkling-only). The preset's VRAM plan beside a desktop is not run: no Windows GPU run in this qualification |

The first G4 run (at `bba2e1655`) is retained with each failure's disposition:

- The benchmark build failed on `linear_topk_keys_bench.cu`, which upstream's concurrency commit
  had moved to the row-window top-k planner the fork does not carry (`bba2e1655` returns it to
  the fork's planner).
- 129 of 138 Op suites passed. The five sparse-GQA suites failed the fork's exact
  decode-column check (a column alone versus inside a 6x8 verification window) at 512 and
  2,053 tokens in every KV format: upstream's planner had dropped the fork's width-independent
  short-window policy (`f8bbe974c`). The FP8 GDN record and snapshot suites threw on upstream's
  new B=9 and B=17 cases on the fork's fused k2560 route (`b01583fcc`). The causal and draft
  sliding-window attention suites aborted because the graph-patch helper called
  `cudaFuncGetParamCount`, which driver 580 lacks (`b836732b8`). After those fixes the causal
  suite failed only its capacity groups, which asserted upstream's K256 cap (`6b112ae67`).
- Qwen3.8-27B with `--yarn-factor 4` and a 1,048,576-token context did not start: causal
  attention refused buckets above K256 (`efd85c78f`).
- `/v1/score` text-form candidates were refused on Inkling-2-Mini: its frontend reported no
  content boundary (`42463e0f8`). Box returned a degenerate box or an internal error, because
  Box reads coordinates one digit token at a time and o200k merges digits (`41a571218`).
- The first serving benchmarks never started because Colab's own service holds port 8080; the
  rerun then stalled because the harness waited for `/health` to equal exactly
  `{"status": "ok"}`, which idle unload had extended (`936955374`, predating the sync). The first
  reference build failed on Transformers 5.22.1, which does not know the model; it was rebuilt
  with Transformers from source.

No numerical criterion was relaxed. The one test whose assertion changed is the causal capacity
contract, from "K512 and M1 are rejected" to "M1 is accepted", which is the fork's documented
envelope.

#### Flash-Next real suites on the G4 (December 2, 2026)

The November 30 qualification did not run the Flash-Next real suites. Run at `8dab6dcbe` on the
same G4 configuration, with the published mixed artifact reframed for the current loader, they
showed seven failures. All seven are absent on the pre-sync commit `ddbff32e5` and present from
`2e94724cd`, the first post-merge commit where the Engine suite builds.

| Failure | Cause | Disposition |
|---|---|---|
| Dynamic-speculation suite: `requires a full-vocabulary proposal head` | The adopted upstream suite keeps the default optimized proposal head; the published artifact stores only the full head | The suite selects the head the artifact carries |
| `concurrency clamp matches pool`: `batch plan differs from execution configuration` | The batch plan was sized once for the requested lanes; the fork's clamp plans again at lower lane counts | Startup takes row geometry from the options of each call |
| `batched matches single` (B=4 and B=8 leave B=1 at top-2 gaps of 0.125 to 0.5), `mtp graphs and ragged batches`, `mtp ragged route trace` | Multi-request packed prefill: the launch's token count selects Flash-Next's short-launch routes, and the route trace published positions past a row's end | One request per prefill step (see divergences). The same requests prefilled one at a time match exactly |
| `prefill chunk invariance`: 3,365 of 3,599 scores differ, up to 7.51 nats | The sparse-GQA cost model plans by launch width | One plan for launches of 256 queries or more (see divergences) |
| `mtp batch target parity`: speculative tokens leave ordinary decode | The replay redesign (`65148de2a`) replaces the bit-exact record and fold contract with mathematical agreement | Accepted (below); the case now holds speculation to itself |

Speculative on/off differences. Before the sync, MTP at K=1, 3 and 5 reproduced ordinary decode
bit for bit: over the eight prompts and 96 tokens of the case, every top-2 logit gap is
identical. After it, the gap differs at about half of the positions, mostly by one to three BF16
logit steps, with swings of several nats on one prompt, and 11 of 24 rows leave ordinary decode, 10 of them
away from a tie.
The effect does not depend on the lane count (identical at 1, 2 and 8 lanes). A control shows it
is rounding-level noise amplified by the model, not a wrong state: ordinary decode with every GDN
decode readout scaled by one FP32 ULP drifts the same way, with the same swings on the same
prompt, and leaves the unperturbed run at the same token on three prompts.

The same comparison on the first 600 GSM8K test problems (temperature 0, thinking off, at most
400 output tokens, eight requests at a time, one build and artifact):

| Arm | Accuracy | Difference to off (95% interval) | Lost / gained | McNemar p | Identical answers | First differences above 1 nat |
|---|---|---|---|---|---|---|
| Speculation off | 75.17% | | | | | |
| Speculation off, repeated | 75.33% | +0.17 ± 0.33 | 0 / 1 | 1.00 | 599 | 0 |
| Speculation off, one-ULP readout noise | 75.00% | −0.17 ± 1.82 | 16 / 15 | 1.00 | 300 | 16 |
| MTP K=1 | 74.67% | −0.50 ± 1.63 | 14 / 11 | 0.69 | 316 | 10 |
| MTP K=3 | 74.67% | −0.50 ± 1.70 | 15 / 12 | 0.70 | 311 | 11 |
| MTP K=5 | 74.83% | −0.33 ± 1.67 | 14 / 12 | 0.85 | 312 | 13 |

The criterion, fixed before the run, was no significant paired accuracy difference to speculation
off; every MTP arm meets it, and none is distinguishable from the one-ULP arm. Limits: the three
MTP differences share one noise source, 600 problems cannot exclude a loss below about two points,
171 baseline answers end at the token limit, and the repeated baseline differs in one answer
where the comparison expected none (prefix reuse order is the suspected cause, not verified). The one-ULP arm was added after
the first results to explain differences at large top-2 gaps. "Above 1 nat" is the baseline's
top-2 gap at the first differing token; the one-ULP arm shows such a gap is no measure of
robustness on this model.

On this evidence the maintainer accepted upstream's rule for speculation. `mtp batch target
parity` keeps ordinary decode exact across batch widths and now requires each speculative request
in a batch to match the same request alone under the same speculation, and its first token to
match ordinary decode. This is the one criterion changed here; the packed-prefill Session test
asserts the one-request policy instead of the lane count.

With the fixes (Linux, G4): all 26 Engine cases, the dynamic-speculation, loading, state,
score-state and reclaim suites and the packed-prefill Session test pass. The sparse-GQA Op suite
passes in all five KV formats (164 to 197 cases each) with a new exact check, `prefill_windows`
(a 768-query launch against the same queries as 256 and 512, at 2,048 and 8,192 tokens of
history, two and four KV heads); without the planner change it fails in ten groups across the
five formats. Not run: Windows beyond an MSVC 19.51 syntax check of the changed sources, the
RTX 5090, the other Op suites (their sources are unchanged) and the 27B, whose packed prefill and
speculative backends this change does not touch.

Cost, measured on the G4 ([performance](../performance.md#flash-next-prefill-with-the-invariance-fixes-on-colab-g4-2026-12-02)):
a single request's prefill is within 1.2% of the tip at every length from 257 to 35,412 tokens.
Eight requests arriving together no longer share a launch: their prefill throughput falls by 74%
at about 90 tokens each, 66% at about 265, 10% at 2.4K and 4% at 9.7K.

#### Physical RTX 5090 upgrade check (December 3, 2026)

The release built from `32bed6387` (`v2026.12.03-v3port.27`) was installed over an existing
install on an RTX 5090 under Windows 11, with Qwen3.8-27B NVFP4 (`nvfp4full`) and DFlash2 and the
configuration unchanged. Nine API checks passed before and after: chat, a tool call, JSON mode,
vision, System One including Box, rerank, a gzip-compressed request and the Supervisor's Chat.
Prefill moved +7.2% and decode −0.3% (three-run medians), and device memory in use rose 38 MiB
([performance](../performance.md#release-20261203-v3port27-on-an-rtx-5090-upgrade-check-2026-12-03)).
The previous build's commit is not pinned, so the speed change is not attributed to this sync's
RTX 5090 routes. This is an upgrade check, not hardware qualification: no Op suite or real-model
suite has run on an RTX 5090, and that qualification remains outstanding.

### Sync through `13ebb92f6` (November 11, 2026)

This sync starts at fork merge `8bcb72c85` and reviews all 33 upstream commits
in `77c2e5e2..13ebb92f6` on `sync/upstream-13ebb92f6`. Source integration and
hardware qualification remain separate. No model artifact is regenerated.

| Incoming work | Fork disposition |
|---|---|
| `9d06bec9d` | Carry native FP4 MoE pipeline handoff synchronization. |
| `41da21f47`, `e8059c32b` | Carry prefill capture under fragmentation, current-input recovery retention, shared identical captures and retry at committed boundaries. Preserve the fork's demand-based discovered-prefix admission. |
| `77418cfec`, `52e7cd7e0`, `13ebb92f6` | Carry removal of redundant prompt work/prefill splits and Jinja rendering, capture lifetime and iteration fixes. Preserve prompt logprobs, reasoning-feature and continuation-frontier readouts. Superseded rewrite execution boundaries are removed. |
| `4461c9683` | Carry typed invalid-input handling for malformed tool history; retain the fork's serving extensions and cancellation routes. |
| `9eff5314f` | Carry complete decode-input warmup outside benchmark measurement/profiling. |
| `5fb5529f0`, `d5d535956..18601ff16`, `928350526` | Carry GLM DFlash2 source, shared draft config/loading, gathered normalization/selection, sparse vocabulary, BF16 KV materialization, configurable RoPE and extended convolution/attention helpers. Spark schedules remain target gated. GLM conversion recipes remain unregistered in the fork product. |
| `23d6de509..d6c26471c` | Carry separated communication backends and native Spark collectives as source; distributed execution stays disabled by default. |
| `68a02c25e` | Remove the completed upstream checklist. |

The fork's test-layout deferral continues. Its original fixtures and numerical
criteria are retained; additional family fixtures cover the new draft helper
contracts through explicit supplemental targets. The fork's top-k workspace and
launch ownership remains canonical, with keys-only merging added beside it.
Native MSVC kernel naming and the fused gated-query RoPE route are retained.
The superseded fixed-theta pair/single RoPE implementation is removed. MSVC
adaptations use exact unsigned lazy-range arithmetic instead of `__int128` and
64-byte TMA descriptor alignment, matching the established fork kernel contract.
Parser errors retain the public cause-only formatting as render errors do.

Release qualification on Colab exposed one retained GDN snapshot fixture creating
its borrowed-stream execution view after graph capture began. Move that validated
view construction before capture, matching the other fixture routes. The Linux
driver rejects the device query during capture; the production Op and its
independent numerical/state criteria are unchanged. The scoring-state fixture
also expected explicit Host RoPE vectors after the sync began eliding linear
positions. It now checks all three actual Device input axes against the exact
zero-based position oracle. Fresh StateImage clearing, exact repeated scores,
stale-binding rejection and complete resource retirement retain their criteria.
The product benchmark guide
now describes the integrated prompt/conversation CLI and decode-prefix warmup;
the superseded corpus/matrix options are removed from that guide.

Verification on Windows 11, MSVC 19.51, CUDA 13.3.33 (`sm_120a`), RTX PRO 6000
Blackwell Workstation Edition (driver 621.14):

- Python 3.11.15 with CPU Torch: 113 artifact/converter tests and eight subtests
  pass, with 16 CUDA-only skips. An attempted collection of the unregistered GLM
  loading script cannot import its deliberately excluded conversion fixture;
  it is outside the fork product checks and does not qualify GLM execution.
- Dashboard: both request tests, TypeScript checks and the production web build pass.
- All seven supplemental CUDA suites pass, covering gathered normalization,
  configurable RMSNorm packing/RoPE, BF16 embeddings, extended dynamic convolution,
  gathered selector/sparse vocabulary, BF16 context materialization and extended
  sliding attention against their independent numerical/state oracles.
- Eleven retained CUDA suites pass with their original criteria: embedding,
  RMSNorm packing/RoPE, sampling/conditional selector/top-k, native FP4 MoE,
  dynamic convolution preparation, BF16 projection and GDN snapshot/record.
  Retained calls now pass their represented epsilon/theta, input kind, vocabulary
  domain, hidden geometry and materialization profile explicitly.
- Initial Windows build failures exposed unsupported upstream `__int128`, an
  over-aligned by-value TMA descriptor, stale retained-fixture API calls and a
  Flash-Next prompt-readout variable whose declaration upstream's prefill cleanup
  removed, plus the fork timing fallback needing to unwrap upstream's optional
  first-token timing. These are corrected. Review also caught the missing keys-only top-k
  chunk helper, an initially wrong retained RoPE test theta and the obsolete
  fixed-theta implementation; all are corrected without relaxing oracle criteria.
- The complete native Windows Release build passes for applications, tests and
  benchmarks; the existing CRT link warning remains. All 40 host/model/API
  CTests pass, covering typed inputs, Jinja/capture lifetimes, cache policy,
  context stores, model binding, token readouts, serving schemas/logging and Supervisor.
- Four additional CTests pass: artifact Device materialization, Python/C++ writer
  interop, complete Qwen state-image isolation/round trips and the retained Q8
  context-materialization oracle. This makes 62 focused CTests in total.
- Flash-Next real-artifact binding/resource plans pass for Text/Vision/MTP and
  scoring selections, without materializing its 70–72 GiB resident weights.

Seven full Qwen3.8-27B NVFP4 checks pass: connected-client HTTP shutdown;
native transaction cancellation, paused ownership and replay recovery for each
of ordinary decoding, MTP and DFlash2; and replay, snapshot, cancellation while
paused and cancellation during replay under actual resource pressure for all
three modes. Ctrl+Break drains the connected resident request in 0.500 s.

The [performance record](../performance.md#windows-upstream-sync-13ebb92f6-2026-11-11)
retains the initial resource constraint (approximately 13 GiB free with the desktop
reserve). Capacity subsequently rose to approximately 45 GiB without stopping
another workload, allowing the full 27B checks above. Against `8bcb72c85`, median
prefill improves 46.1% for the 42-token ordinary request and 6.6% for the 4,002-token
MTP3 request; median decode changes are +0.8% and +0.9%. Ordinary decode ranges
overlap. MTP accepts 191/191 drafts instead of 190/194, so decode includes different
speculative work. Workspace peaks increase by 0.38 MiB and 1.0 MiB within the same
reported 535 MiB reservation; reported GPU/Host allocations match at displayed
precision. These results do not isolate a kernel gain or measure all CPU/resource
costs. Resident Flash-Next execution was held during this Windows stage;
the subsequent G4 qualification below covers its Linux resident route.
Physical RTX 5090, Spark/distributed and GLM runtime qualification are not
established by this source sync.

#### G4 release qualification (November 11, 2026)

Linux Colab G4: RTX PRO 6000 Blackwell Server Edition (97,887 MiB), driver
580.82.07, CUDA 13.3.73, GCC 13.3.0, CMake 3.31.10 and Python 3.11.17.
The full native applications/tests/benchmarks build passes after installing the
image's missing `liburing-dev` prerequisite. Public source is fetched at its
explicit commit. Tests use the mixed Flash-Next artifact at Hugging Face revision
`ef61b3c856f91e58a58e41a5a6269b6c8648d266`; all four published v3 input files pass
their hashes. Offline canonical reframe preserves the payload and produces the
same canonical entry as the workstation artifact, without requantization.

- All 33 selected native contracts pass, including the seven new draft-helper
  suites, eleven retained CUDA suites, artifact/materialization, context,
  frontend/Jinja and Flash model/state contracts. None is skipped.
- Real-artifact binding passes, followed by all 26 resident Engine cases:
  backend rejection and concurrency admission; graph/eager and batch parity;
  ordinary/MTP Host round trips; cache turnover and conversation chains;
  expert/ragged traces; logprobs/structured output; scoring, prefix independence,
  hidden readout and chunk invariance; vision reuse; MTP generation, batching,
  target parity, long FP8, concurrent reuse, shared-prefix promotion and staged
  materialization. Reclaim and scoring-state checks also pass.
- Initial failures are retained: the GDN fixture queried its stream during
  capture, and the scoring fixture required an explicit Host position encoding
  after linear-position elision. The former is corrected before capture; the
  latter now checks every actual Device RoPE axis against the same exact oracle.
  State clearing, exact repeated scores and retirement criteria remain intact.
  The corrected GDN test also passes natively on Windows. Qualification uses
  `3071cc26a` for the 33 contracts, binding, Engine and reclaim, and `aad9f9113`
  for the corrected scoring fixture and benchmark smokes. Both retain the product
  implementation of `546fb9999`; subsequent release-record edits are documentation.
- Four ordinary/MTP3 benchmark smokes pass at 582 and 2,202 prompt tokens, three
  measured generations each, all reaching 65 output tokens. Every measured
  prompt is fully reused after the benchmark's prefix warmup. These are absolute
  cached-prompt observations, without a matched preceding Flash build; detailed
  timings, allocator costs and limits are in the
  [performance record](../performance.md#flash-next-g4-release-qualification-2026-11-11).

This establishes the selected Linux resident Flash-Next behavior on Server
Edition. Current Windows resident Flash-Next, physical RTX 5090, expert offload,
GLM and Spark/distributed routes are not qualified by these G4 checks. The earlier
ordinary Flash decode cost remains recorded; these smokes do not establish its
removal. Historical System One quality/calibration scores are not rerun here.

### Sync through `77c2e5e2` (November 10, 2026)

This candidate starts at fork `f6443b0ef` and reviews all 63 upstream commits in
`a754fcf3..77c2e5e2` on `sync/upstream-77c2e5e2`. Source integration is committed
as `8bcb72c85` and integrated into `workstation`. Qualification
is limited to the checks recorded below. The October/November release integration
notes below remain historical evidence for their named revisions.

| Incoming work | Candidate disposition |
|---|---|
| `d49b9af76`, `7fdc0eca5`: native FP4-Local storage and Ops | Carry shared representation/materialization support for multiplier NVFP4, CSF32 compressed scales, MXFP8 and FP32 block scales. Retain the fork's FP32-row FP8, U4Z8 PLE and INT64 representations. Native activation calibration carries the actual multiply/divide operation and per-expert operands. |
| `98d52545f..f083cbf83`: MoE streaming, product normalization and shared FFN tuning | Carry the incoming implementations, including `454c5e7a6`'s tiny-input correction. Spark-specific schedules remain target-gated. |
| `68ffe5107..611e31907`: Linear projection, split and SwiGLU schedules | Carry the incoming kernels and shape policies while retaining the fork's FP32-row split registrations, KV-first Flash segmentation and independent qualification criteria. |
| `a5fb8f472..361dbbd19`: shared FFN, KDA, KPool, mHC, embedding and RMSNorm | Carry shared/target-selected implementations; source presence does not qualify Spark or GLM5Next. |
| `62674baee`: formatting | Carry with the affected upstream sources. |
| `77c2e5e27`: recovery and shutdown | Adopt zero-frontier direct resume, recovery ownership until the next commit, restoration/progress observations and Engine stop before HTTP worker joins. Retain nonblocking fork snapshots and cancel preparation on the fork's prompt-description route as well as generation and token counting. Windows handles Ctrl+Break through the same control thread as Ctrl+C/SIGTERM. |

The 53 conflicted paths comprise 29 content conflicts, 22 modify/delete conflicts
and two file-location conflicts. The existing deferral of upstream's consolidated
Op-test topology continues: retain the fork's independently owned fixtures and
port relevant behavior, rather than resurrecting removed suites or relaxing their
criteria. Add the incoming exact native-format codec oracle, with MSVC compile
options and explicit OpSuite linkage, alongside those suites. Retain Supervisor
checks and add the live-client shutdown test, using a hidden dedicated console
and Ctrl+Break on Windows instead of Python's forceful SIGTERM implementation.
GLM5Next recipe activation and its model-specific conversion fixture remain
outside the fork product; shared native-format converter tests are retained.
Distributed execution stays disabled by default. No new artifact is downloaded
or regenerated for this candidate.

Initial verification on Windows, Python 3.11.15 with CPU Torch: the
artifact/converter suites pass 113 tests and eight subtests, with 16 CUDA-only
cases skipped. Five initial failures were stale activation-scale and matrix-scale
field names in retained fork callers; these are updated without changing the
criteria. The TTFT suite has 84 passes and five HTTP-cancellation failures. All
five failures reproduce in the same environment on an exported `f6443b0ef`
baseline (four other cancellation cases pass); the transport implementation and
that fixture are unchanged by this sync. This existing Windows benchmark-client
limitation is retained, not attributed to the new Engine shutdown path.

Native Windows Release builds applications, tests and benchmarks with MSVC
19.51 and CUDA 13.3.33 (`sm_120a`); the existing CRT link warning remains.
Initial build failures exposed stale projection and calibration calls in the
retained fixtures and in Flash-Next's split PLE projection. The latter now
uses each prepared parent's policy, as workspace planning does. The fixture
updates keep their original represented operands and criteria.

- On the RTX PRO 6000 Blackwell Workstation Edition (driver 621.14), all 51
  focused CTests pass. They cover artifact materialization and Python interop,
  the exact native-format codecs, affected BF16/FP8/NVFP4 projection and split
  routes, GDN snapshot/record, KDA, MoE, RMSNorm, embedding, PLE Host preparation,
  serving schemas, telemetry, context scheduling and Supervisor. Both upstream
  dashboard request tests, TypeScript checks and the production web build pass.
- Seven real Qwen3.8-27B NVFP4 checks pass: native transactions and four pressure
  scenarios (replay, snapshot, cancel while paused and cancel during replay) for
  each of ordinary decoding, MTP and DFlash2, plus the eager HTTP shutdown test.
  A connected non-streaming request received HTTP 503 and Ctrl+Break drained the
  candidate process in 0.438 s. The Windows fixture needed a dedicated console
  broadcast with its sender protected; a process-group signal alone did not
  deliver the event when a new console was created.
- Flash-Next's real-artifact binding and resource plan pass for Text, Vision,
  MTP and scoring selections. The generation plans require 70–72 GiB of
  resident weights before runtime allocations. Resident Flash-Next inference
  cannot be exercised alongside the live desktop workload with its reserve.

The [paired performance check](../performance.md#windows-upstream-sync-77c2e5e2-2026-11-10)
uses `f6443b0ef` and matched single-lane 27B workloads. Median prefill is 1.5%
faster for the short ordinary request and 0.9% slower for the 4,002-token MTP
request. Ordinary median decode is 0.2% slower; median MTP decode and draft
acceptance match. The allocation reports match at displayed precision; minimum
reported free memory after startup is 17.8 GiB. This limited comparison does
not qualify Linux, physical RTX 5090, resident Flash-Next or Spark execution.

### Prior release integration after the config qualification snapshot

At this stage the deliverable was the upstream sync and a stable `workstation`
release. Qwen4 preparation and other product work were parked. Worktree removal
followed release acceptance, retaining unique source work and required evidence.

The candidate integration from `4126ecf4` through `7131c0b9` is source work, not an
accepted `workstation` merge or hardware-qualified release. It carries unified Engine
observations, native execution timing, benchmark grouping/priming, optional full
vocabulary Q4 MTP heads, and MTP history/commit changes. Distributed and Spark
implementation sources are carried with distributed execution disabled by
default; they do not activate a multi-GPU or Spark product in this fork. The
existing deferral of upstream's consolidated Op-test reorganization continues;
the fork's independent oracle fixtures must migrate to the selected native APIs. A full Windows
build of the merge found six that had not: RoPE, Context KV materialization, GDN conv snapshot
and record, KDA, and the OrcaRouter tokenizer. They now build against the native APIs with their
criteria unchanged. LinearSplit's Flash profile now uses the KV-first segmentation that the model
binds, and the query-first order is checked as rejected. The prefix fixture runs on Windows and
skips only its instance-failure case, which needs dynamic-linker interposition.

Host compilers before MSVC 19.51 reject a `constexpr` kernel alias read inside a nested lambda
(C2326). Five launchers therefore name the kernel template at the launch; the kernels, schedules
and arguments are unchanged. The `22c225b60` sync brought three more, now eight (see its Windows
verification).
The three new Spark expert-partition benchmarks depending on that rewritten
fixture suite are deferred with the unsupported target, rather than registered
against absent fixtures in the Windows/RTX build.

Upstream's startup configuration removes flags that the previous stable launcher wrote into every
first-run profile, so a preserved profile would stop the engine from starting. The Supervisor
therefore replaces retired flags once at managed startup, keeping the earlier file as
`.pre-migration`. This is a deliberate fork divergence from the rule against compatibility paths:
the engine still rejects those flags, and the table lives only in the Supervisor. It also no
longer aborts when a saved command line is invalid, and httplib now turns an exception in a
dashboard handler into a 500.

Adaptations retain Windows dependencies and I/O, NVML-based desktop budgeting,
the concurrency clamp, scoring/reference/hidden readouts, logprobs, expert traces,
quiescence and the qualified Host-PLE split-graph implementation. MTP history
selects the contiguous prefix only for an actual contiguous stored projection;
the existing two-region packed artifact retains its native projections without
runtime repacking. Resident Device-PLE execution is a separate incoming route.
Periodic CUDA/system resource samples do not enumerate NVML processes; NVML stays
authoritative for device-wide startup admission and desktop reserve protection.
The Supervisor HTML moves from its oversized C++ literal to LF-pinned RCDATA with
an explicit build input dependency. This addresses the compiler limit reported
on MSVC 19.50. This is an independent port, not an
application of Patrick's still-unpublished patch or a new MSVC 19.50 qualification.
The attention-prefix real fixture accepts a strict positive
`NINFER_TEST_DESKTOP_RESERVE_MIB` override, keeping its normal reserve default.
This supplies the explicit 2 GiB setting in the physical-5090 report without
lowering the product default or silently changing other qualification profiles.
Windows MSVC 19.51/CUDA 13.3 builds the server, Supervisor and nine affected CPU
test targets. All nine CTests pass: native timing, benchmark reporting, Supervisor,
request logs, metrics, serving options, OpenAI schema/Responses and Anthropic schema.
The full CPU converter suite passes 63 tests plus eight subtests; ten CUDA cases
are skipped in the CPU-only Python 3.11 environment. The Supervisor serves the
exact original 388,554 LF bytes; an HTML-only edit rebuilds its resource and the
restored payload is served exactly again. Browser interaction is not qualified.

That byte-equality check left a verification gap found during the next unit:
the initial extraction included 31 C++ string-fragment delimiters inside the
HTML. File and HTTP bytes matched, but the JavaScript was invalid. The delimiters
are removed and both embedded scripts pass Node's parser. A permanent dashboard
syntax CTest checks the shipped resource when Node is available. The rebuilt
Supervisor serves the corrected 381,482 LF bytes exactly, and both served scripts
parse. Browser interaction and final-package verification remain pending.

The candidate unit integrates `7131c0b9..1fcc6dc5`: joint Context capacity,
unified State/KV backing, semantic/intermediate capture policy, bounded Flash
prefill/replay frontiers, Host placement accounting, direct-I/O alignment, JPEG
decode parity and admission/reclaim overhead. Windows MSVC 19.51/CUDA 13.3
builds server, Supervisor and the selected CPU targets. All eleven selected
CTests pass, including joint-capacity budgets and dashboard JavaScript parsing.
Affected evaluation/corpus/TTFT Python checks pass 87 tests plus three subtests
after correcting the invocation path and installing PyYAML in the existing
Python 3.11 environment. This is not hardware or release acceptance.

Context capacity is now a byte budget shared by recurrent state and all KV
histories, with automatic sizing as the default. The token-capacity API and
separate extra-state quota are retired. Desktop reserve remains 8 GiB by default;
the intermediate automatic slack floor is superseded below by upstream configurable planning headroom. Optional lane clamping
checks complete model-declared concurrent working sets against actual record
packing, including state, instead of dividing a KV token quota by max context.
Startup also checks available Host RAM on discrete Windows/Linux GPUs. Earlier
performance and exact-MTP-count findings remain; the changed resource contract
requires an explicit, comparable final-source qualification profile.

The Supervisor edits byte quantities, consumes physical Context occupancy, and
leaves model-dependent feasibility to the Engine. Its former 8 KiB/token
shortfall retry heuristic is dropped: it cannot represent shared State/KV storage.
`auto` uses the Engine planner; explicit byte requests are not silently reduced.
Old token-based slider limits, estimated capacity ratios and retry notices are
removed with that policy. Windows JPEG builds use libjpeg-turbo through
`JPEG_ROOT`; packages include its runtime DLL and IJG/license notices. Independent
fork Op oracles and fused FP8 schedules remain, adapted to State record offsets;
their numerical execution on this unit is pending.

The earlier standalone preparation interfaces `selected_block_attention`,
`qsa_indexer` and `ple_ngram` have no callers in either native model package.
They are retired with their duplicate test targets: production mathematics and
independent qualification fixtures now belong to `ops/qsa.h`, `ops/ple.h` and
their native implementations. This also removes the obsolete page-ID cache
representation from the selected-block interface. Historical measurements remain
historical evidence; they do not qualify the replacement production routes.

Initial build failures included obsolete API callers, duplicate memory-query
definitions and a missing BF16 head source registration. The converter checks
exposed optional chunk sizes in the fork's NVFP4/U4Z8 methods and a synthetic
fixture missing explicit encoding metadata; these are corrected. Windows link
warning LNK4098 remains. Other product/test targets, numerical GPU execution,
Linux, resource/performance comparison and final-source 5090 acceptance are
still pending. Earlier failed exact-count acceptance and
adverse timing/resource findings remain in the qualification record. Physical
RTX 5090 acceptance and maintainer acceptance in issue #37 are still required.

November 4 release preparation also updates first-launch provisioning to the v3
entry header and component metadata, removing the obsolete v2 checkpoint-ID
registry and removed GDN-state CLI flag. The Engine retains artifact/architecture
admission. Setup selects ordinary decoding without an MTP component and MTP K=3
when present: Qwen3_5MTP uses its optimized head and Qwen4ExpMTP uses its required
full shared head, with the default 8 GiB desktop reserve.
The focused Windows fixture checks reproduce the v3 rejection on the old launcher
and pass 33 focused checks on the replacement, including Unicode paths, recipes, optional
names, malformed/legacy inputs, port conflicts and settings preservation. Installer
and real-profile acceptance are recorded separately from these setup-only checks.
The first optimized-head default incorrectly included Flash-Next; the explicit
Flash fixture reproduces that error and the corrected default uses the supported
full shared head. The setup link also explains the published legacy artifact's
offline reframing prerequisite.

The unsigned Windows release candidate at `ce7d9de5` passes isolated install, same-version upgrade and
uninstall; installed binary hashes, minimal-PATH application startup, the nested
hwloc notice and preservation of operator files/settings are checked. The real
16K/C2/32K-KV FP8 MTP initial profile passes health and structured generation on
the workstation PRO 6000 after other GPU memory is freed; its first attempt
correctly refused insufficient free VRAM. The launcher-only head/default/link
corrections retain the same dense arguments and Engine/DLL hashes, so that real
dense inference evidence is reused alongside the new setup regression checks.
The same initial profile passes on G4 at a 24 GiB Engine budget. This does not
qualify physical RTX 5090 or native Windows Flash-Next execution; issue #37's
committed-source and maintainer acceptance gates remain open.
That release candidate does not contain the later `1408277a` source stage below.
The release-preparation fixes are also carried onto `sync/upstream-1408277a`.
Its freshly built launcher passes the same 33 setup checks, and its CLI/server
start with `--help` under the packaged DLL-only PATH. A first fixture-copy attempt
used the wrong Supervisor output directory and failed before tests; the corrected
path passes. Installer lifecycle evidence above remains specific to the `ce7d9de5`
payload rather than a newly packaged `1408277a` installer.

| Item | Value |
|---|---|
| Fork line | `workstation` (named `port/upstream-v3` until September 28, 2026), based on upstream [`bace20dc`](https://github.com/Neroued/ninfer/commit/bace20dc70249eed6402b66d4852c6c3f9612905) (September 24, 2026) and merged with upstream `e31bc99b` in `e2a149f1` and `d44ab584` in `d29866c9` |
| Last merged upstream commit | [`1408277a`](https://github.com/Neroued/ninfer/commit/1408277a4168c912b96d070c5063b869b55171f1) on `sync/upstream-1408277a`; source integration and scoped G4/Windows evidence are separate from acceptance |
| Pre-v3 fork line | `research/qwen4-flash-next` at `87812bc8` (September 26); the source for Flash-Next |
| Current sync | Reviewed incoming work through `1408277a` is integrated with the adaptations and rejections below; `workstation` and Patrick's `sync/upstream-64d10fbf` acceptance branch remain separate |
| Current target | `1408277a` (October 18, 2026); the remaining 176 commits through `a754fcf3` are under review. Physical RTX 5090/final-source acceptance and native Windows Flash execution remain outstanding |

### Source stage: `64d10fbf..1408277a` (November 5)

The isolated `sync/upstream-1408277a` branch adapts the next 52 upstream commits,
ending before the native-session/rank rewrite. Its initial source builds on Linux
and Windows and passes the affected numerical/behavioral checks below. The matched
resident comparison exposes Flash decode costs; the selected rejection below
repairs the material ordinary-decode losses in the final matrix. It is not the
accepted release source. The remaining upstream
work through `a754fcf3` is still under review. Neither this candidate nor the
release preparation changes Patrick's `sync/upstream-64d10fbf` acceptance branch.

Carried source includes common CPU/x86 ownership, explicit expert schedules and
offload ownership, recovery/cache fixes, incremental tool streaming and resident
the independent Engine admission dependency fix from `1408277a`. The branch
rejects that commit's coupled Qwen4Exp graph composition, retaining the fork's resident
prefix/PLE/suffix and separate head/sampling graph while adapting to the new
expert schedules and per-step draft handoffs. Proposal trace copies remain before
the shared draft buffer is reused.
Windows keeps static internal libraries, native
overlapped I/O, MSVC intrinsics, NVML desktop memory accounting and its Supervisor
fixtures. Fork scoring/logprobs, repetition controls, route observation, startup
concurrency clamping and resident execution remain part of the adaptation.

Target-private source separation is carried for `sm_120a`; both fork GPUs use the
`rtx5090` selector. Spark/ARM support and its public presets are deferred. The
upstream consolidated Op-test rewrite is deferred as a unit: the existing fork
Op targets, independent oracles and additional regression cases are retained.
This deferral is separate from importing production source ownership changes.

Qualified fork schedules are retained across the source moves: fixed-width HC
normalization/injection reduction, canonical HC parent recognition with separate
injection support, paired split-K8 FP32-control GDN, the 512-expert sorting network
and the BF16 sparse-attention query-partition/two-CTA value path. These choices
retain prior qualification. The initial adaptation additionally passes 20 selected
Linux numerical/protocol tests (including nine Op suites and all five sparse-QSA
cache formats), four CPU cache/recovery/tool contracts and two GPU context-store/
KV-history tests. Python 3.11 passes 201 tests with eight subtests and three skips;
the skipped CUDA converter cases require CUDA-enabled PyTorch and remain unqualified.

On the G4, dense native MTP transactions, attention-prefix B2/B4 with FP8 KV,
96 JSON requests across ordinary/MTP and eager/graph modes, all 26 resident Flash
Engine cases, bounded Host ordinary/MTP eager/graph execution at 32 and 28 GiB,
and the initial 16K-context/C2/32K-KV/FP8 MTP profile at a 24 GiB Engine budget pass.
Host route-trace checks also pass at 28 GiB. Each bounded run registers
67,948,068,864 Host expert bytes with 16 workers; it does not establish throughput
or physical RTX 5090 acceptance. Resident causal readouts have a maximum
9.53674e-7-nat difference, and all 3,599 chunk-invariance scores agree exactly.

Native Windows MSVC 19.51/CUDA 13.3 on the RTX PRO 6000 Workstation passes 26
selected Op/protocol/context/recovery tests, dense native MTP transactions,
attention-prefix B2/B4 with FP8 KV and 96 JSON requests across the same four modes.
CLI, server and Supervisor build. C4267/C4018 and LIBCMT warnings remain. This
does not qualify Windows Flash execution or Patrick's MSVC 19.50/physical 5090
configuration. Direct-test setup initially omitted runtime DLLs; the corrected
PATH and preflight pass. No numerical tolerance was changed to obtain a pass.

The [original matched matrix](../performance.md#next-upstream-stage-original-resident-composition-2026-11-05)
retains every rate/wave range and CPU, peak-RSS, startup and GPU-resource cost.
All MTP acceptance counts match, but the original ordinary Flash long-prompt/C4 decode rates
fall 2.087–2.820%. Upload and event-placement prototypes do not repair this;
their favorable short-prompt results do not replace the adverse original matrix.
Other split/head/wait prototypes also retain long-prompt costs and are removed.

After rejecting the coupled rewrite, 24 new Flash processes plus 24 reused,
unaffected dense processes validate the same 720 measured-request matrix. Ordinary
Flash decode medians improve 0.049–1.326% against `98b6c010`. Residual costs remain:
C4 ordinary P512 wave median +0.030%, one C1/P2048 wave pair +1.891%, small long-MTP
decode losses, 2.641–4.492 MiB additional peak RSS, and up to +0.077 s paired load
time. The larger short-MTP gain from the rejected implementation is given up.
The two campaigns have different inherited Linux nice levels, matched within
each pair; detailed conditions, complete ranges and attribution limits are in
[performance](../performance.md#selected-rejection-of-the-coupled-graph-rewrite).

The selected source passes all 26 resident Engine cases again, four fresh Linux
graph/PLE contracts, bounded ordinary/MTP eager/graph execution at both budgets,
all three Host route-trace cases at 28 GiB, and the initial startup profile at a
24 GiB Engine budget. Windows CLI/server/Supervisor rebuild and five graph/PLE/
transport checks pass; the unaffected dense and Op results above are reused.
No tolerance or acceptance criterion was relaxed. Later shared workspace,
thinking-accounting and listener fixes are separate follow-up ports.

### Next candidate: native sessions through `71cdd615`

The isolated `sync/upstream-71cdd615` worktree is evaluating the next runtime
boundary, using `e1ab9af3` as its baseline. Upstream's LocalExecutor still executes
one rank/device on the Engine worker thread without a network or collective
communicator. This candidate must preserve the fork's platforms, serving and
readout extensions, System One, numerical policies and selected Flash graph
organization while adapting Session/ContextDirectory and physical Program ownership.
Source integration remains uncommitted pending disposition of the original
proposal-count gate and measured costs; the functional evidence below does not advance the accepted
merge-base, release source or physical RTX 5090 acceptance. Later distributed
execution and model activation remain separate product decisions.

The adaptation carries generated/prompt logprobs, causal reference/argmax/hidden-row
readouts, repetition and prompt-membership state across the native Work, frame,
result and Session boundaries. Readout staging is planned and owned by each rank;
logical Sessions retain durable observations across pause/replay. Flash keeps the
selected prefix/PLE/suffix graphs, separate head/sampling, and per-step draft/trace
handoffs. PLE upload readiness and consumption events stay outside captured bodies.
The Engine's physical-capacity fence now waits for native execution retirement as
well as logical owners, gates new admissions and preserves held request deadlines.

Focused Windows object compilation initially passes 60 dense/common and 48
Flash/runtime translation units. Full products, tests and benchmarks subsequently
build on Windows MSVC 19.51/CUDA 13.3 and G4 Linux/CUDA 13.3.73. Windows passes 44
selected contract checks, including the distribution-readout test against
independently calculated represented-input log probabilities and exact BF16 rows;
G4 passes 43 selected checks, including its ELF CUDA-failure injection. Python 3.11
passes 22 serving-corpus checks on each platform.
The first full Windows build exposed missing CPU-executor test links, missing
standard-library includes, Linux-only benchmark/loading resource calls, nonportable
constant evaluation/compiler identification and an offload graph friendship lookup.
Those source issues are repaired. Linux shared-library linking additionally
exposes missing direct CPU-executor dependencies in MoE test consumers; their
explicit links repair the affected targets on both platforms.

Native Windows PRO 6000 passes dense MTP transactions, both ordinary/MTP
physical-capacity fences, FP8 attention-prefix B2/B4, causal target/reference/
argmax/hidden-row readouts, reasoning-feature semantics and 96 structured JSON
requests across ordinary/MTP and eager/graph routes. G4 passes the same dense
routes plus ordinary/MTP snapshot, replay and cancellation with request readouts.
The scoring fixture reports a 25.7344 maximum hidden-row difference between its
1,537-token and 1,000-token windows on both the accepted Windows baseline and
this adaptation. Its deterministic repeated-window, final-row, reference/argmax
and feature checks pass; this does not establish exact prefix invariance across
different prompt lengths.

The first G4 Flash suite rejects all 26 cases before inference: the incoming
ModelDefinition forces NF4 for PLE, excluding the fork's supported U4Z8 artifact.
The definition now binds logical extent and leaves representation admission to the
existing PLE loader, which checks complete NF4 or U4Z8 shard geometry. The focused
binding check and both platform builds pass after this repair.
A subsequent ordinary graph/eager token comparison fails because the adaptation
keeps captured QSA context tiers but drops the accepted eager launch-envelope
policy. Restoring that shared policy for sequence, step/verify and eager draft
calls repairs the focused parity check; the accepted baseline passes the same
check on the same G4. The updated Windows and Linux builds pass. The complete
26-case G4 resident suite subsequently passes text/Vision, ordinary/MTP,
eager/graphs, prompt/generated/causal readouts, long-prefix reuse and route traces.
All 3,599 causal scores match exactly across its 1,024/1,536 versus 4,096-token
chunks; causal versus prompt readouts differ by at most 9.53674e-7. Physical-capacity
fences pass for ordinary/MTP. Bounded Host execution passes at 32 and 28 GiB,
including ordinary/MTP eager/graph behavior and Host trace cases; its registered
expert backing is 67,948,068,864 bytes (63.28 GiB) plus other Host/OS resources.
This is functional capacity evidence on G4, not Host-offload throughput or
qualification on a 64-GB-RAM RTX 5090 desktop.

The Flash score-state fixture initially used the wrong artifact environment
variable and skipped; the correct invocation then exposed an invalid assertion
that QSA's host visibility bound must equal the 65-token live frontier. The Op
contract defines an upper bound, which the accepted context envelope can exceed.
The corrected fixture retains exact positions, valid counts, state-image reset
and stale-binding guards, checks the bound contains the live frontier within
capacity, and adds exact repeated-fresh score checks. It passes without changing
production mathematics or the Op's numerical criteria.

Windows DFlash2 passes native transactions, graph K7/B8 with Vision, eager K7/B1,
snapshot/replay/cancellation with readouts, and graph tools at C2. An initial tools
invocation supplied a string where concurrency is numeric; the corrected command
passes. Native Windows Flash real-model execution and physical RTX 5090 acceptance
remain unverified for this candidate.

The 24 GiB/C2/16K-context FP8 MTP3 initial profiles pass on G4 for both dense and
Flash, including live token/text closed-set scoring and repeated shared-prefix
requests. That probe catches a pre-existing `/v1/score` bug on both this candidate
and accepted `e1ab9af3`: each long text option scores only its final period. Counting
a separately rendered generation prompt does not locate the content of the actual
assistant continuation. The frontend now carries its proven supplied-content byte
boundary through media expansion and exact tokenization into
`PromptSummary::continuation_frontier`; serving inspects each actual continued prompt
without submitting inference. A missing exact boundary is an explicit candidate
error. A first prototype using the reasoning frontier also included inserted
thinking controls and was rejected by the whole-candidate byte oracle. The final
HTTP check passes short/multi-token/UTF-8 options, complete bytes, positions,
log-probability sums, normalization and repeated requests on both G4 models. The
frontend's text/media and inexact-boundary tests also pass. The final Windows full
build, five refreshed frontend/schema/HTTP checks and real-model HTTP score probe
pass too.

The matched matrix initially stops at dense C4/K3/P512: baseline versus candidate totals are
357/354 rounds, 1,050/1,041 drafted and 408/411 accepted tokens. The difference
repeats in row four in all three repetitions; P2048 and the other rows match.
A focused single-repetition probe reproduces it and observes identical generated
token IDs, so this does not establish a target-output regression or an accepted
performance gain. Collection then completes the original 48 processes/720 request
records without waiving the failed count criterion; the other 15 profiles match
every row's counts and accepted-position histogram. The complete wave/phase-rate
distributions, CPU/startup/RSS/layout costs, rejected diagnostic probes and profiling
limits are in the [initial native-session comparison](../performance.md#initial-native-session-comparison-2026-11-05).
The count difference and precise arithmetic attribution remain under investigation.
This candidate is not accepted for merge or release.

The incoming consolidated KV append target is adapted to retain the fork's additional
D256 prefix oracle cases: all five cache formats, both head counts, ragged eight-row
graph replay, 129-column eager prefixes, exact codec bytes and untouched guards.
The retained BF16 batched kernel uses 256 threads. Its new metadata interface
passes the retained independent codec/state cases on Windows and Linux PRO 6000.

### Staged follow-up: startup configuration through `4126ecf4`

A separate `sync/upstream-config-4126ecf4` worktree stages `0a239945`, `f8790a78`
and `4126ecf4` on the NativeSession review snapshot. These are source-integration
candidates, not an advance of the accepted merge-base or a hardware/release acceptance.
The NativeSession original exact-count comparison gate and its adverse results above remain open.

`qualification/native-config-4126` packages the NativeSession and startup-config
review source for independent builds and physical RTX 5090 qualification. This is
a source snapshot, not the upstream merge or acceptance; the accepted fork line
and reviewed upstream merge-base remain at `e1ab9af3` / `1408277a`.

The candidate carries unified TOML/argv/default/model layering and vendored MIT
toml++ 3.4.0. The fork's model aliases, secret-file authentication, desktop reserve,
automatic sizing floor and concurrency clamp, expert observation, System One and
rerank settings join the same schema and source-reporting path. CLI context defaults
move from 2048 to 8192 and omitted KV follows the final context. The existing serve
Host default, 8 GiB plus eight native StateImages, now uses one shared helper on
either supported GPU. Explicit
zero/false/model/default values retain their documented distinctions.

The old product parsers and superseded flag names are removed. Supervisor child
arguments, examples, serving benchmarks and active references migrate with them;
the independent `ninfer_bench` command contract is unchanged. The Supervisor keeps
its JSON process/model catalog, uses shared scalar/parser logic for launch checks,
and derives reserve choices from resolved Engine telemetry. A zero tray reserve
is emitted explicitly. Exact decimal quantities use portable uint64 carry arithmetic
instead of upstream's `unsigned __int128`; config/key files open with native
filesystem paths on Windows. The previously unconsumed automatic sizing floor now
participates in the common startup planning cushion; default planning is unchanged,
and custom floor resource effects require their own qualification.

Complete Windows MSVC 19.51/CUDA 13.3 and Linux G4 CUDA 13.3 builds pass, as do
15 affected Windows CTests and 14 Linux CTests across the selected and follow-up
runs. Initial caller migration failures included a path/string mismatch, old Flash
fixture field names, and overbroad option-member substitutions; they are corrected.
A build started during editing also linked a stale library before the new planning
helper existed; the subsequent complete build passes. The initial Supervisor fixture
aborted because its old partial MTP argv did not specify K; it now represents a
valid C4/MTP3 startup. Mixed Windows separators in a diagnostic fixture and six
serve-corpus cases with omitted/default proposal-head flags are corrected.

All 22 Python 3.11 serve-corpus and 49 affected TTFT campaign/measurement tests pass
on Windows. The broader 87-case TTFT run initially had six failures: one UTF-8
fixture decoder assumption is fixed, while five unchanged HTTP-cancellation timeouts
also reproduce on accepted `e1ab9af3`. A trace shows a Windows socket read remaining
blocked after shutdown. Those five benchmark-transport cases remain unqualified on
Windows; this configuration unit does not change that transport. Linux passes all
109 corpus/TTFT cases. No all-green broad Windows TTFT run is claimed.

Real startup/HTTP probes pass two dense profiles on Windows and G4, and resident
and 32-GiB bounded-Host Flash profiles on G4. They cover relative TOML/key/log paths,
file/argv/zero/false/list precedence, authentication, aliases, defaults, generation,
configured rerank and complete UTF-8 candidate scoring. The default C1/8192 profile
resolves Host context to 9,821,569,024 bytes for dense and 9,515,212,800 for Flash;
its requested 2-GiB automatic sizing cushion is reported by the live Engine. The
layered C2/16K MTP3 profile selects explicit 32K FP8 KV, graph execution and zero Host
cache; Flash additionally checks bounded expert trace output.

Native Windows resident Flash additionally passes all 26 public Engine cases on the
RTX PRO 6000 Workstation Edition (driver 621.14, MSVC 19.51/CUDA 13.3), using the
canonical entry of `igorls/Qwen3.8-Flash-Next-mixed-NInfer` at `ef61b3c856f91e58a58e41a5a6269b6c8648d266`.
Each loaded Engine checks zero Host expert weights; text-only ordinary device weights occupy
75,172,951,040 bytes and MTP weights 76,769,669,632 bytes. Coverage includes eager/graph
and batch parity, context recovery/reuse, traces, structured output/logprobs, causal
scoring/hidden readouts, Vision, MTP K1/3/5, long FP8 and concurrent reuse. Causal-score
versus prompt readout differs by at most 9.53674e-7 nat; prefix and tested prefill-chunk
comparisons are exact. The initial route assertion incorrectly required the optional
offload summary on resident execution; it was corrected to the existing summary
contract before the full rerun. Windows Host experts remain unqualified for available
RAM, and physical final-source RTX 5090 acceptance remains pending.

The standalone Windows launcher also migrates reserve and optimized-head arguments;
36 existing/extended checks pass, including real parser admission for dense MTP,
Flash MTP and non-MTP profiles without loading their metadata-only fixtures. Initial
PowerShell 5.1 test failures exposed implicit JSON decoding and an inherited module
path; explicit UTF-8 reads and the normal Windows module environment resolve them.
Installer JSON reads now use explicit UTF-8, and its license list includes toml++.
The dashboard reads the canonical output-budget flag and keeps unreported TOML
values unknown. Supervisor rebuild/tests and dashboard JavaScript syntax are checked;
browser interaction and a new full installer install/upgrade/uninstall are not claimed.
No throughput or resource improvement is claimed for this unit.
Spark, GLM5Next and distributed execution activation remain deferred.

### Shared fixes ported ahead of the remaining range

These adaptations do not advance the reviewed merge-base beyond `1408277a` or
activate later multi-rank/model support:

- [`d602894a`](https://github.com/Neroued/ninfer/commit/d602894abcd071c273003f021258f46608aab447):
  `WorkspaceLayoutBuilder` preserves its cursor and peak when aligned byte or
  tensor planning overflows, including inside a scope.
- [`419d637d`](https://github.com/Neroued/ninfer/commit/419d637db97b8213eab5e5f67887f340d601fdc9):
  `ThinkingBudgetStats` counts accepted model thinking tokens even without a cap.
  Discarded previews, partial closing markers, EOS and raw/presented output retain
  their transaction semantics. This removes the fork's optimization that left
  semantic tracking dormant without a budget; the additional CPU tracking on
  unlimited reasoning is not benchmarked. The fixed-corpus timing matrices above
  do not measure that route.
- [`a062e016`](https://github.com/Neroued/ninfer/commit/a062e0165ef2c26e433b92c639b5484539a48765):
  Linux explicitly uses `SO_REUSEADDR` so a closed listener can be rebound while
  the active listener remains exclusive. Windows retains its existing socket setup.

All three Linux regression fixtures fail before these fixes. On Windows the
workspace/accounting regressions fail before the fixes; the new Linux socket
cases are platform-guarded and are not claimed as Windows execution. After the
fixes, seven memory/frontend/transport/graph/PLE checks and three OpenAI/Anthropic/
tool-constraint tests pass on each platform, with no skips. CLI/server rebuild and
Linux executable help checks pass. The preceding CUDA mathematical and real-model
evidence is reused; these changes do not alter CUDA arithmetic or normal workspace
layout. Physical final-source acceptance remains separate.

### Final-tip adaptation (October 23–28)

The October 28 repair addresses dense MTP and ordinary Flash decode before the
merge commit. The original baseline and workload remain the comparison
authorities. Dense target verification accidentally repeated its final
normalization, vocabulary projection and argmax; the duplicate is removed.
The dense acceptance divergence begins at one BF16 SiLU-gated D128 norm output
in prefill. The specialization now uses the generic row's BF16x2 pair grouping,
restoring baseline tokens and acceptance in the focused probes. Plain and
Sigmoid-gated profiles retain their upstream grouping. Both SiLU profiles satisfy
the existing FP64 accuracy budget; this is a consistency/performance choice,
with no claim of improved general accuracy.

The Flash candidate uses a fixed local sorting network for the 512-expert,
top-10 router and a vectorized single-token NVFP4 Down projection that includes
the prepared shared term. Other router shapes retain their original sorting.
All NVFP4 vector widths use the same two FP32 accumulation chains, and separate
and fused shared Down use the same dot reduction. There is no new activation
cast, workspace allocation or runtime weight packing. The first fast fusion
passed its independent Op oracle but failed two of 26 real Engine cases at a
0.125-nat reference gap, beyond the unchanged 0.05 criterion. The split control
passed both. Aligning the vector reductions fixes those two cases, and all 26
resident Engine cases pass on the corrected source. The expanded independent
MoE residual-output oracle, RMSNorm/gated-norm suites and both dense MTP
integration checks pass. Windows CLI/server/Supervisor and affected test targets
build; an earlier stale-object link failure is resolved by a coherent rebuild,
with the existing LIBCMT warning retained. Ordinary/MTP K=3 Host execution passes
in eager and graph modes at both 32 and 28 GiB, registering 67,948,068,864 Host
expert bytes with 16 workers. The original paired method and baseline are retained.

The first complete repair comparison validates 48 process records and improves
15 of 16 wave medians. The remaining C1/P512 Flash ordinary median costs 0.453%
(-0.316 to +1.143%). A paired profile shows more GPU work despite less GPU idle
time. The follow-up splits single-query BF16 sparse-GQA value columns across two
CTAs, preserving the key partitions, probability scaling and warp reductions.
It duplicates key/cache tile work, with no new workspace. The independent BF16
oracle and cross-width invariance checks pass, as do all 26 resident Engine
cases on this selected source. Bounded Host checks also pass at both budgets.
Other query counts and quantized-cache schedules retain their existing implementation.
The final comparison validates 24 new Flash processes and the 24 unaffected dense
processes. Fifteen of 16 wave medians improve: dense MTP improves 0.12–1.49%,
and Flash ordinary C4 improves 2.97–3.30%. Flash C1/P2048 improves 1.55%; C1/P512
retains +0.021% (-1.070 to +0.236%), despite a lower mean wave time. Its paired
decode-rate median is 0.233% lower despite a higher mean rate. Independent
baseline/self pairs exhibit P512 wave drift of +0.032 to +0.133%; this quantifies
measurement limits without proving equivalence or removing the adverse A/B result.
Dense C4 MTP also retains small decode-rate losses and one +0.301% wave pair.
Short Flash MTP gains are smaller than the pre-repair candidate's, while long
MTP improves. All ranges, numerical tradeoffs and CPU/RSS/sequence/workspace/
startup GPU costs remain in the [repair comparison](../performance.md#final-repair-comparison).

Earlier shared-Down scalar/four-row fusions and shared Gate/Up fusion passed
their oracles but were slower and are removed. Sparse-attention query staging
passed all five cache-format oracles but added 8 KiB of shared memory without a
consistent timing gain and is removed. An iterative top-k alternative likewise
provided no consistent benefit over the sorting network and is removed. The
complete measurements and rejected approaches are retained in performance.
The shared Gate/Up two-chain, value-column-per-warp and four-CTA attention
alternatives also pass their affected oracles but give mixed timing; they are
removed. The selected two-CTA source is restored and rebuilt after these trials.

October 28 continuation: the prior managed checkout had been removed, but its
Git recovery snapshot preserved the complete pending merge. That source has been
restored into a fresh isolated checkout, with `64d10fbf` still the merge target.
The shared workstation checkout has not been changed. New build/test evidence
is saved outside the managed checkout. The recovered merge and qualified repairs
are committed on the local sync branch; publication and deployment are separate.

The initial matched campaign and focused profiles exposed resident launch and
HC injection costs; their complete workload table, unfavorable results and
resource costs are retained in [performance](../performance.md#initial-matched-comparison-before-resident-graph-optimization).
The follow-up captures the immutable resident traversal in two graphs around PLE
instead of per-layer cache/CPU handoffs, while Host placement keeps those handoffs.
HC injection assigns one 256-thread CTA to each stream with a uniform reduction
across token widths. The October 28 Linux candidate/baseline builds, affected
HC/MoE mathematical checks, 116 Python tests and independent template comparison
pass. Windows CLI/server/Supervisor and selected test targets also build; all
three Windows CPU NVFP4 dispatch tests pass. The new resident candidate passes
all 26 public Engine cases, including exact chunk invariance, ordinary/MTP
graph/eager and batch parity, Vision, scoring, trace neutrality, restoration and
concurrent reuse. Bounded Host execution also passes ordinary/MTP K=3 in eager
and graph modes under both 32 and 28 GiB Engine budgets, at the unchanged target
parity criterion. Each run registers 67,948,068,864 Host expert bytes. The complete
matched follow-up results and remaining costs are recorded in performance. The older
26-case pass below predates these two performance changes.

The first follow-up measurements still show a material ordinary-decode cost.
The maintained converter groups HC Down/injection into one native parent, but
the legacy reframer left them independent and therefore selected a separate
injection traversal. An exact-byte regression reproduces the missing parent for
Text and MTP. The reframer now copies those operands into the maintained packing
without requantization; its five focused Windows tests pass. Python 3.11 passes
117 tests and eight subtests on the G4, and the corrected artifact passes all
26 resident public Engine cases with unchanged criteria. Final bounded Host
ordinary/MTP K=3 eager/graph runs also pass at 32 and 28 GiB. Before the repair
above, the native-HC checkpoint used 24 new Flash processes and 24 unaffected
dense processes, with three paired processes per point. At that checkpoint,
Flash ordinary wave medians remained 0.14–7.56% slower;
short-prompt MTP improves 19.92–22.86%, while long-prompt wave medians are near
neutral and their per-request decode rates still fell. Dense MTP remained
1.54–12.74% slower. Full ranges, acceptance, CPU/RSS/workspace and startup costs
are retained in the [final measurement](../performance.md#final-native-hc-comparison-2026-10-28).

The same profile attributes 26.559 ms to the separate shared-expert Down kernel
at Flash C1K0 P512. A subsequent NVFP4 vector prototype folded that projection
into routed Down, preserving per-lane FMA order, warp reductions, expert-rank
summation and the final shared contribution. It built on Linux and Windows and
passed the unchanged block-scaled oracle. A one-process timing probe failed to
show a benefit at either P512 or P2048, with longer wave times than the preceding
HC-parent-only probe. This unpaired probe does not establish a stable slowdown,
but provides no performance reason to retain the added complexity. All seven
prototype files were restored at that checkpoint. The later selected single-row
vector route above uses a different geometry.

The adaptation through `64d10fbf` is committed on the local `sync/upstream-64d10fbf` branch.
Linux G4 runtime checks pass; physical RTX 5090 and native Windows GPU acceptance
remain outstanding.
The combined native Qwen4Exp package keeps resident CUDA experts and adds upstream's
bounded Host expert placement. Its public Engine route also carries the fork's
logprob/scoring readouts, repetition penalty with prompt membership, and routed-expert
observation. The common startup also restores optional concurrency clamping using
complete KV page groups, preserves an explicit pool's tail pages after clamping,
and owns the metadata needed to retry Host placement after discarding a resident
candidate. Their Linux resident/bounded runtime checks pass on the mixed artifact;
the other hardware and artifact qualification limits above remain applicable.

The converter now uses the canonical Qwen4Exp logical bindings, batched NVFP4 layout,
per-Use activation divisors, dedicated Flash-Next template and shared frontend.
`qwen3_8_flash_next` selects upstream's NVIDIA-backed representation;
`qwen3_8_flash_next_mixed` encodes the fork's mixed allocation from official BF16
sources. They are distinct recipes with distinct numerical inputs. The retired
private expert-layout alias is not accepted by the canonical loader or codecs.
Existing fork packed-v3 artifacts require the explicit
`python -m tools.convert.reframe_qwen4_exp SOURCE DESTINATION` command beside their
continuation files. It preserves the original payload and companions, packs byte-exact
BF16 HC Down/injection parents and router/shared-score controls, deinterleaves
per-head attention query/gate code rows and their FP8 scale words, joins adjacent
shared gate/up views, and stores the
previously implicit unit activation divisor. It does not quantize at load time.
The reframing tests cover cross-file tensors, exact control copies, preservation of
the original files, exclusive creation, and removal of partial output after I/O failure.

October 23 qualification history follows. Intermediate failures and incomplete
runs are retained; later explicit passes supersede only the affected checks.
The October 28 continuation above governs the resident graph/HC follow-up.

- Before the resident graph/HC injection follow-up, the resident candidate passes all 26 Flash-Next public Engine cases on
  the replacement G4, including ordinary/MTP Text and Vision, graph/eager, batch
  parity, scoring, exact 3,599-score chunk equality, tracing, context restoration
  and concurrent reuse. The five affected HC/MoE/FP8/QSA oracle suites pass.
  These supersede the intermediate failures below for the resident route.
  The broader run and focused corrections cover 179 selected CTest entries:
  177 pass, with OrcaRouter tokenizer and reasoning-feature real tests skipped
  for missing artifacts. Three script oracles initially
  failed because the test runner had deleted their native probes; rebuilding the
  probes makes all three pass. The maintained template failure below was a source
  defect and was fixed separately. The initial whole-inference timing results
  and their regressions are recorded in performance; follow-up acceptance is pending.
- The initial extension of bounded Host execution to MTP K=3 exposes a target-parity failure at
  both 32 and 28 GiB Engine budgets: the first differing decision has a 0.125-nat
  reference gap, beyond the unchanged 0.05 criterion. Ordinary graph/eager passes
  at both budgets. Each configuration registers 67,948,068,864 Host expert bytes;
  MTP leaves less Main expert-cache capacity. This blocks acceptance until the
  CPU and router corrections below.
- A direct CPU NVFP4 column-invariance regression reproduces batch-dependent
  expert sum order. Fixed route-rank accumulation closes the ordinary regression.
  A second regression with a tiny BF16 neighbour exposes a group-wide switch from
  BF16 dot products to FP32; the safety choice is now per column. All three CPU
  qualification routes (native dispatch, forced AVX2 and forced FMA) pass both
  exact-column checks and their unchanged independent FP64 criteria on the G4.
  The fixed-rank output tile uses 160 KiB of worker stack rather than 16 KiB;
  full 256-column grouping adds 10 KiB of member metadata. The three CPU checks
  and selected product rebuild also pass on Windows. This correction alone does
  not close the real 32 GiB MTP failure: its gap remains 0.125. The 28 GiB rerun
  now passes ordinary/MTP eager and graphs; its remaining first divergence has
  a zero reference gap. Timing is unmeasured.
- Fixing cache capacity at 22 GiB and waiting for all extra experts to become ready
  still leaves a 0.125-gap MTP failure after the longer prompt; those diagnostic
  policies were restored. The standalone 512-expert router separately used a
  vector reduction only at T=1 and MMA at wider windows. Its new exact-column
  regression fails across the short widths. The router now retains the complete
  NVFP4 route's continuous per-lane reduction through 48 columns. The independent
  block-scaled oracle and exact-column checks pass, as do integer MoE and common
  mixed-execution checks. The real 32 GiB ordinary/MTP eager/graph rerun now
  passes at the unchanged criterion, as does the Windows product and affected
  target build. The 28 GiB rerun also passes ordinary/MTP eager and graph
  execution. No cache cap or additional cache wait is retained. Router timing
  is unmeasured; these budget tests do not qualify physical RTX 5090 execution.
- Windows 11, MSVC 19.51 and CUDA 13.3: CLI, server and Supervisor built. Eleven
  focused CPU/public-header/I/O/PLE/schema/metrics tests passed, including NF4 and
  U4 split-plane disk reads, cache reuse, cancellation and corruption handling.
  CUDA event-record fault injection uses the Linux linker wrapper; it was not
  exercised on Windows. The `LIBCMT` linker warning remains.
- Python 3.11 on Windows: 113 artifact/converter/serving-corpus tests passed; three CUDA-only
  conversion tests were skipped. Synthetic text-only and multimodal official
  checkpoints are read back against independent BF16, FP8, NVFP4 and U4 oracles.
- Colab RTX PRO 6000 Blackwell Server Edition, CUDA 13.3: the first final-tip
  product build and HC/LinearSplit/U4 focused checks passed. Three A8 QSA K/V
  oracle failures were fixed by retaining A8 for Q/G and using A16 activations
  for the narrow K/V tail. Criteria were unchanged; the performance cost has
  not been measured. The initial real graph/eager run failed before execution
  because the old router/shared operands were not one contiguous native parent.
  The explicit reframe now prepares those parents; its real-model acceptance
  remains pending.
- On the October 23 replacement G4, both baseline and candidate selected products
  built. Eight focused HC/LinearSplit/U4/MoE/PLE checks passed, including the
  independent selected-expert ID oracles and NF4/U4 disk preparation. A final
  startup recompile and canonical real-model acceptance remain in progress.
- The explicit reframe and full loading/materialization retry now pass on that G4.
  The loader test's upstream-only FP8 MTP assertion was corrected to check the
  mixed artifact's NVFP4 operands and explicit unit activation divisors separately.
  The resident scheduler initially exhausted eight reader slots on 48 layers;
  its shared plan now sizes those slots from the traversal. The first real Engine
  run after that fix still fails graph/eager parity, batched near-tie criteria and
  Host/Device continuation parity, with malformed text. Differential probes found
  exact embedding and PLE values but a 171% relative-L2 jump at the first QSA output.
  The old packed attention parent interleaves query/gate rows per head; the initial
  reframe incorrectly treated them as two contiguous groups. Reframing now copies
  those rows and their FP8 scales into canonical order. An exact BF16/FP8 regression
  test failed before this correction and passes afterward. The corrected artifact
  restores coherent text. The first complete rerun passes 16 of 25 Engine cases:
  admission, page-based concurrency clamping, catalog turnover, conversation chains,
  ordinary tracing, ordinary/MTP structured output and logprobs, causal score,
  Vision/reuse, MTP/reuse, MTP graph/ragged execution, long FP8 MTP, ordinary/MTP
  long concurrent reuse, shared promotion and the materialization ledger. Graph/eager,
  B=2/4/8 target parity, ordinary/MTP Host continuation, MTP tracing, causal prefix
  independence, chunk invariance, hidden readout and MTP target parity fail.
  Bounded Host execution also fails graph/eager parity. Dense 27B prefix, preemption,
  tools and scoring pass; grammar fails with a KV page-reservation error.
  These are unresolved gates, not final-model acceptance or performance evidence.
- The NVFP4 GPU MoE dispatch restores the fork's A16 vector route through 48
  columns in both complete and routed expert Ops. An isolated two-prompt B=2
  check fails with upstream's T=1-only policy and passes with T<=48 at the same
  near-tie criterion. Independent FP64 oracle coverage now includes T=47/48/49;
  the NVFP4 oracle rerun passes. Both ordinary and MTP Host/Device continuation
  checks now pass, while graph/eager still differs on prompt 4. This route change can
  also affect short prefill; no performance or memory improvement is claimed.
- MTP expert tracing now maps valid logical columns to their physical mirror
  offsets and excludes inactive proposal rows and padded verification columns.
  The trace fixture permits the ordinary final decode when only one output remains
  and checks the actual proposal/verification extents. The short ragged-row
  regression fails before the fix and passes afterward, alongside ordinary and
  MTP trace output-neutrality checks on the real artifact.
- NVFP4 prefill uses fixed expert-rank reduction instead of atomic output
  accumulation. With the A16 policy held fixed, the causal-prefix check improves
  from a 4.86628-nat worst difference to zero, and exact hidden-readout equality
  passes. Graph/eager still fails with either reduction, so that remains a
  separate issue. Fixed reduction stores ten FP32 expert contributions per token
  instead of one routed sum; its buffer is 360 MiB larger at T=4096. Total planned
  workspace and performance costs remain to be measured. The oracle also checks
  repeated identical FP32-output prefill calls without relaxing numerical criteria.
- Runtime rechecks native context-copy dependencies immediately before executing
  a reserved unit. Concurrent grammar requests exposed a fresh admission pinning
  a shared KV tail after the resident's unit was reserved; executing the stale
  runnable decision then required an unreserved COW page. The corrected scheduling
  check passes the dense grammar run, including mixed constrained/unconstrained
  requests that previously failed. Flash-Next and broader recovery checks are pending.
- Eager and captured decode now share the same finite QSA context envelope.
  With all other arithmetic held fixed, the eight-prompt graph/eager test fails
  with exact-length eager envelopes and passes with the graph's rounded envelopes.
  MTP proposal and target calls use the same rule. The envelope-only prefill
  trial still fails chunk invariance (worst difference 7.6695 nats, versus 9.4893
  with the original envelopes); it was insufficient. The later joint HC/norm/QSA
  correction below also fixes the prefill envelope.
- The first new repeat-output oracle fixture incorrectly requested FP32 output
  from complete MoE, whose public output is BF16; it was rejected during graph
  capture. The fixture now checks routed FP32 and complete BF16 outputs at their
  actual public boundaries. The corrected NVFP4 oracle suite passes, including
  repeated identical prefill outputs and the 47/48/49-column boundary.
- The next complete Engine run passes 23 of 26 cases. Remaining failures are
  ordinary batching, MTP target parity and prefill chunk invariance. B=1 tokens
  and their top-2 readouts now come from the same generation, removing the earlier
  fixture's dependency on a separate graph run. Both ordinary/MTP Host restoration,
  all three trace cases, causal-prefix independence and exact hidden readout pass.
  Bounded Host execution also passes graph/eager parity under a 32 GiB budget;
  this is Server Edition correctness evidence, not RTX 5090 hardware qualification.
- HC prefill Down now uses four K partitions across the wide-window schedules.
  Its new exact-prefix regression fails on the variable-partition schedules and
  passes with fixed partitioning, alongside the unchanged FP64 HC oracle. This
  alone does not fix model chunk invariance: the worst score difference is still
  8.03798 nats. Boundary captures then find two differing BF16 values at the first
  HC mix, caused by the earlier normalization schedule changing with window size.
  The normalization prefix regression fails on ExpandNorm and CombineNorm before
  retaining the paired 256-thread reduction, then all three norm suites pass with
  unchanged FP64 criteria. With fixed HC partitioning, fixed normalization and an
  instance-wide QSA prefill envelope together, all 3,599 scores match exactly for
  1,024-, 1,536- and 4,096-token chunks. Fixed normalization alone still fails at
  up to 8.8505 nats. These are joint requirements; an envelope change alone was
  insufficient. The HC/QSA timing and resource tradeoffs have not been measured.
- The cleaned-up HC/MoE implementation passes all five affected CUDA suites on
  the replacement G4, with the existing FP64 numerical criteria. The complete
  dense 27B prefix, preemption, grammar, tools and scoring rerun passes, as does
  page-based concurrency clamping. Python 3.11 passes all 116 tests, including
  the three CUDA-only conversion tests skipped on Windows. The first Linux
  Python attempt lacked pytest; installing the test dependencies resolves it.
  The current Windows build and all eleven focused CPU checks pass again.
- Flash-Next ordinary and MTP batch parity still fail after the joint chunk fix.
  Ordinary B=2/4 first differs at a reference gap of 0.125; MTP K=3 also has a
  3.375-gap failure. These block acceptance. FP64 dot products against captured
  head weights locate the difference before the vocabulary head. Layer and
  attention captures then find differing BF16 query/gate values from identical
  attention inputs: single-column and segmented batched projection use different
  K reductions. Earlier small-HC and shared-expert vector-policy trials
  did not close parity and were restored; the combined trial also introduced
  larger MTP failures. No timing gain is claimed for these trials.
- The segmented FP8 attention projection now retains one A16 reduction through
  48 columns. Its new seeded finite-code regression fails at T=2/8/16 as well as
  the former A8 widths and passes after the fix, alongside independently decoded
  FP64 checks. Permissive-policy cases through 48 now use the existing A16
  criterion, matching the selected arithmetic, rather than the former A8 budget.
  Ordinary B=2/4/8 generation passes its 48-token check. The longer ordinary
  control still fails at a 0.875 reference gap, and MTP still fails at this stage.
- The joint short-window correction also keeps HC Down/Up schedules uniform,
  retains FP32 shared-expert activation through the vector route, and keeps A16
  activations in the FP8 output projection through 48 columns. The eight-prompt,
  96-token ordinary control and MTP K=1/3/5 now match exactly in the focused run.
  The HC, NVFP4 MoE and FP32-scale FP8 suites pass their FP64 oracles. Omitting
  shared-vector execution reintroduces a 1.375-gap ordinary failure and MTP
  failures; omitting output A16 reintroduces MTP gaps up to 2.75; omitting uniform
  HC reintroduces 0.125-gap ordinary/MTP failures. All three are necessary for
  this workload. Broader final-configuration acceptance and matched timing and
  resource comparisons remain pending.
- QSA short-window probability partitions restore the fork's
  width-independent policy. FP16 probabilities depend on each partition's
  maximum; varying the partition count changes represented values. The direct
  single-query versus 48-query regression fails on the upstream partition policy
  at 512- and 2,053-token histories and passes with fixed partitions. The full
  sparse-attention suite passes across all five KV encodings with unchanged FP64
  criteria, including the new exact-column check.
  Its first build exposed a test-helper argument mismatch, now corrected. The
  Windows fixture uses the existing independent software FP16 codec where MSVC
  lacks `_Float16`; Linux keeps its native FP16 oracle.
  The latest Windows CLI, server, Supervisor and affected Op test builds pass;
  native Windows GPU execution is still unqualified.
- The broader suite finds a maintained Flash-Next template continuation failure:
  thinking-off assistant prefill omitted the empty think block required by the
  serving contract. The template now matches generation's prologue while retaining
  exact content whitespace. The earlier dedicated whitespace fixture conflicted
  with that contract; it now checks both the required prologue and unchanged
  whitespace. All nine template tests, including the independent Python/C++
  renderer comparison, pass on Windows after the correction.
- A previous replacement Colab session expired before its final logs were saved.
  An unrestricted test/microbenchmark build exhausted its disk while copying the
  new entry. That copy and affected links are invalid and must be repeated after
  reclaiming task-owned build outputs. Completed focused results above are not
  a full-suite or final-model pass. The new instance builds selected targets and
  saves completed logs locally.

RTX 5090 and native Windows GPU execution remain qualification gates. Matched G4
resident results against the pre-sync fork are complete and retain the regressions
above. Server Edition results do not qualify the desktop PRO 6000 or an RTX 5090.

The fork syncs by merging `origin/master` into the fork line, never by rebasing or cherry-picking
upstream work. Each merge records every upstream change it brings in here as integrated, deferred
or reverted, so the merge-base is the reviewed point. A rejected upstream change is reverted in the
fork line (or device-gated) with its measurement recorded; a deferred one names the condition that
would make it useful.

## JSON response whitespace repair (October 31, 2026)

Fork [issue #38](https://github.com/igorls/ninfer/issues/38) reports sampled JSON string
prefix corruption on workstation 2b62e8e5. Both that source and the b387a949 sync candidate
compile JSON bodies with compact separators, excluding otherwise valid whitespace-bearing
tokens. The new CPU regression fails on the unmodified candidate with structural whitespace
rejection. This establishes the mask restriction; it does not independently reproduce the
reported sampled-output frequencies or explain an incomplete response's finish reason.

The isolated fix/json-response-whitespace patch adapts
[upstream 9822c38d](https://github.com/Neroued/ninfer/commit/9822c38d7dba8d7f9d1bd5382d314ef24a4b34e8):
JSON bodies admit structural ASCII whitespace, including around the root value, and container
const/enum literals retain the same policy without changing quoted leaf data. Tests cover
formatted and malformed JSON, unchanged schema assertions, tokens spanning whitespace and
punctuation, speculative mask preview/confirm/discard, continuation/reasoning boundaries and
the JSON-body/tool union. Native Qwen argument framing is retained.

This is a selected source adaptation beyond the reviewed upstream point, not a full merge
through that commit or an advance of the sync merge-base. Patrick's acceptance candidate and
the Qwen4 preparation branch remain unchanged.

Native Windows validation uses MSVC 19.51.36260, the configured CUDA 13.3.33 toolchain and
Python 3.11.15 with the independent jsonschema requirement. Both new JSON and composed-tool
regressions fail before the production change and pass after it. Five selected CTests pass
in 5.25 s: grammar, JSON/schema, regex/choice and the JSON/schema and regex independent oracles.
The production tool-contract/grammar/parser sources and their existing test source also pass
in a focused CPU link, followed by all three Python tool-schema oracle tests. That focused
link does not establish a full model-runtime/product build. The ordinary registered target
for the same test source is ninfer_qwen_tool_constraints_test.

The first independent-oracle attempt lacked jsonschema; installing tests/text/requirements.txt
in an isolated Python 3.11 environment resolves that setup failure. A November 4 rerun under
the Windows default code page exposed Unicode input encoding failures in the JSON oracle.
The JSON and tool-schema probes now explicitly use UTF-8 for their subprocess transport,
so the same Unicode cases do not depend on an inherited UTF-8 process environment.
Existing MSVC C4834 and
vendor pragma C4068 warnings remain. That October 31 check did not run a GPU workload,
HTTP model process, live acceptance, throughput or resource comparison.
Reported punctuation can also be schema-valid string content, and length/cancellation can
leave a valid but incomplete prefix, so this fix does not claim to resolve every malformed or
undesirable answer in the issue.

November 4 live validation of source `98b6c010` builds the CLI and server on Linux,
and the CLI, server and Supervisor on native Windows. The full registered tool-constraint
target is used, rather than only the earlier focused CPU link. Eleven selected Windows
CTests pass, followed by the registered tool-schema oracle (three Python test methods).
Nine selected Linux grammar/protocol CTests pass. These are selected checks, not full suites.

| Platform | Hardware/toolchain | Dense artifact | Live JSON requests |
|---|---|---|---|
| Native Windows 11 | RTX PRO 6000 Blackwell Workstation Edition; MSVC 19.51, CUDA 13.3.33, Python 3.11.15 | local v3 `qwen3_8_27b_nvfp4_dflash2.ninfer`, 23,719,760,222 bytes | 96/96 complete, valid JSON, matching the requested two-field shape; no suspect name prefix or length termination |
| Linux Colab G4 | RTX PRO 6000 Blackwell Server Edition; driver 580.82.07, CUDA 13.3.73, Python 3.11.18 | `neroued/Qwen3.8-27B-nvfp4-NInfer@a107ba1b5b0609d9ca90d5ed61439f5f5cc7d64d` | 96/96 with the same outcomes |

The workload uses the issue's bird prompt without an extra JSON system instruction,
thinking disabled, a 300-token output limit, BF16 KV, context/pool 4096 and concurrency one.
Each platform covers ordinary and MTP K=3 with the optimized proposal head, both eager
and CUDA Graph execution. For each mode and each of strict `json_schema` and `json_object`,
there are ten temperature-0.7 seeds, one greedy request and one temperature-0.7 stream.
The same seeds repeat across modes; these are request counts, not independent statistical
trials. JSON parsing and the two-field schema are checked independently. The object-only
format does not itself guarantee those fields; its observed contents also match them here.
The Windows and Linux artifacts differ, so this is not a numerical comparison between devices.

Initial HTTP probes used benchmark-style arguments instead of the server's positional model
and `--max-context`; those commands failed before model loading and were corrected.
The Windows tests retain the 8-GiB desktop reserve, bound the test Engine to 32 GiB and
leave the existing service running. This validates the exercised JSON routes, not interactive
frame latency, general model-content quality, physical RTX 5090 execution, or every serving
capability. There is no new throughput, latency or peak-memory comparison for this repair;
the earlier merge's measured costs and adverse results remain applicable to its recorded scope.

## How to maintain this document

Update an entry when its implementation or evidence changes. Record the upstream source, affected
model and workload, the fork commit, qualification and remaining work. Status values:

- **Candidate:** reviewed; implementation and local qualification remain.
- **In progress:** adaptation or qualification has started; state the unfinished acceptance work.
- **Integrated:** present in the fork line, with the commit and the actual qualification scope.
- **Deferred:** keep the reason and the condition that would make the change useful.
- **Reverted:** removed or device-gated in the fork line, with the measurement.

Source integration and hardware qualification are separate claims. Detailed performance results live in
[performance](../performance.md) and its [RTX PRO 6000 records](../performance/rtx-pro-6000.md);
link them here.

## Upstream `81c8ce09..64d10fbf` (assessment, October 19, 2026)

**Status: In progress; full merge and GPU qualification incomplete.** Implementation
was authorized after the assessment. The contained grammar trial is carried in
`58cd4222` on `sync/upstream-64d10fbf`; the first 24-commit upstream merge is
`d3ffa5b3`. The original assessment comparison is committed
`workstation` at `2b62e8e5` against upstream
[`64d10fbf`](https://github.com/Neroued/ninfer/commit/64d10fbf9f8e6bfc79ab0570b94674c5b9997929).
There are 77 upstream commits and 166 fork-only commits after the common ancestor
`81c8ce09`. A dry merge reports 187 unique unmerged paths, including 59 in Ops,
25 in the native Qwen4Exp package, 16 in Qwen3.5 and 27 in tests. Directory-rename
messages are additional to that path count. Similar features exist on both sides;
patch-equivalence filtering does not eliminate any of the 77 upstream commits.

The user's target is **both RTX 5090 and RTX PRO 6000 Blackwell, with native Windows
retained**, and a fork that can add capabilities beyond upstream. Preserve the
GPU-resident Flash-Next execution route. Also assess upstream's CPU/GPU expert
execution as a useful route for the 5090; do not blanket-reject it because the PRO
6000 has more VRAM. Runtime placement should follow the supported model's actual
resource plan, with separate qualification for resident and offloaded execution.

### What upstream's Flash-Next design addresses

The upstream model reference accounts for 63.281433 GiB of Main routed experts,
27.126954 GiB of PLE NF4 tables and about 10.257616 GiB of fixed GPU weights with
all components enabled. It places the complete Main expert source on Host, PLE on
disk, and a capacity-bounded expert subset on GPU. Small-column missing experts
run on CPU; larger columns stream complete bank windows to GPU.
`qwen4_exp::Startup::plan` rejects the non-Host candidate, and `materialize`
requires Host backing. This is a different execution/representation choice from
the fork's existing resident expert banks, mapped U4Z8 PLE and offline-baked MTP
banks.

This design is consistent with upstream's stated RTX 5090 target; that attribution
is an inference from the documented target and placement. It is not evidence of
a speed gain or loss. At this revision upstream's performance index explicitly
says that Flash-Next has no published result page in its serving campaign.
See the upstream [model/weight accounting](https://github.com/Neroued/ninfer/blob/64d10fbf/docs/maintainer/qwen4_exp-model.md)
and [execution reference](https://github.com/Neroued/ninfer/blob/64d10fbf/docs/maintainer/qwen4_exp-execution.md).

### Improvements worth evaluating

| Priority | Change | Recommendation and limits |
|---|---|---|
| First contained trial | `0a8530d4`: length-bounded JSON string masks | Bring forward if the native CPU grammar and independent schema/language checks pass. Counted character-unit state avoids expanding each remaining length into a separate matching state; upstream adds boundary, UTF-8/escape, speculative-preview and rollback cases. It applies to either GPU. No model throughput improvement is established. |
| High | `19367582`: calibrate the actual configured CUDA Graph set before final KV sizing | Adapt. Our startup queries device-wide free memory and enforces a desktop reserve, but that does not replace measuring graph allocation and retained driver memory. Carry both protections into the combined planner. Keep explicit KV capacity/features, bounded OOM recovery and truthful startup telemetry. The upstream commit itself discloses an unexplained 14 ms decode regression in one comparison, versus about 1 ms in reverse order; no inference gain is established. |
| High for 5090 Flash-Next | Main expert cache, CPU/GPU MoE and bounded PLE preparation | Adapt as additional native placement/execution capability, while retaining GPU-resident execution when it fits. This is a capacity feature, not yet a demonstrated speed improvement over resident execution. Account for full Host backing, registered ranges, worker CPU cost, GPU cache/windows, RAM, disk I/O and desktop headroom. |
| Kernel candidates | HC, QSA, fused PLE gate, 10240-wide offset RMSNorm, NVFP4/block-FP8 MoE | Compare against the fork's actual kernels and operands. The fork already carries optimized HC/PLE/QSA and recent FP8/NVFP4 dispatch tuning. A new upstream implementation is not automatically an improvement over those paths. Check supported widths, public BF16 rounding boundaries and independent numerical oracles before A/B timing on either GPU. |
| Architecture/maintenance | Op family organization, LinearSplit, shared Qwen frontend, complete continuation and KV-prefix ownership | Adopt deliberately across callers and both native architectures. Explicit ownership and fewer duplicated context implementations can benefit maintenance; the moved files alone are not a runtime speed result. Preserve recovery, scoring, grammar, readouts, expert tracing and fork prefix-admission behavior. |
| Representation/quality candidate | NF4 PLE, imported block-FP8 MTP, source-backed converter and dedicated Flash-Next template | Evaluate independently of offload. These alter actual stored operands, logical bindings and/or template behavior. Importing the MTP block-FP8 representation avoids the fork's NVFP4 bake, but changes memory requirements and numerical inputs; quality, acceptance rate and speed are unmeasured. Existing v3 framing does not make the two Flash-Next artifacts interchangeable. |

### Portability and fork protections

A straight merge does not satisfy native Windows:

- `src/core/CMakeLists.txt` unconditionally requires Linux x86-64, including for
  resident-only use. Core also links `hwloc>=2.5` and `liburing>=2.5`.
- CPU topology/ISA discovery uses `<cpuid.h>`, and MoE worker compilation uses
  GCC/Clang `-mavx*` flags. Port discovery, affinity, floating-point mode and
  per-ISA compilation/dispatch to MSVC without making CPU support a configure
  failure for an otherwise supported GPU route.
- The new Core file/read-queue layer replaces the fork's Windows-aware Artifact
  file I/O with POSIX direct reads, `io_uring`, `eventfd` and `poll`. Preserve
  alignment, exact-read/error handling, cancellation, buffer ownership and
  completion-before-reuse with a native Windows implementation.
- Graph calibration and new startup candidates must retain NVML device-wide
  accounting, the configured desktop reserve, optional concurrency clamping and
  the fork's blocking CUDA synchronization default.
- Forward-port fork tuning and correctness changes through renamed files. In
  particular, upstream's moved FP8 TMA kernel still releases an input stage once
  per consumer warp, while the fork counts/releases every consumer thread.
  Do not overwrite the fork's staged-input handoff fix. Re-run its alternating
  identical-weight/cold-buffer regression after migration.
- The comparison baseline excludes the shared checkout's 35 tracked modifications
  and five untracked path entries. Active HC fusion, MTP/proposal and FP8 work
  overlaps this sync. Reconcile those changes when their owner finishes; absence
  from this committed baseline does not mean their behavior is superseded.

### Complete change inventory

Every one of the 77 upstream commits appears once below. Candidate means reviewed
for purpose and integration constraints; it does not mean implementation,
numerical qualification or hardware performance qualification has passed.

| Area | Upstream commits | Initial disposition |
|---|---|---|
| References and planning | `84d1cf02` `dc8b58fb` `30e3a92f` `be9ad8a3` `fbd285b5` `c6f47b52` `f1ace85e` `6e772ee3` `93fb1874` `64d10fbf` | Candidate: reconcile active references with dual-GPU and Windows contracts; completed task plans should not become new permanent authorities. |
| Qwen4Exp Ops | `f2620157` `be12563a` `d6a8de0e` `1a9d676e` `30b489f6` `d02703e2` `fc4e3331` `e70fc17f` `47cdc08a` `fbcd8504` `6a4104fd` `f7d3090b` `70a11f12` `5989682a` `642d588f` | Candidate: compare GDN, HC, PLE and QSA with fork implementations and preserve observable rounding/state semantics. Benchmark relevant production shapes on both GPUs before replacing optimized kernels. |
| Conversion and representations | `d8c0fa6f` `7c4c5e3e` `9cdbf221` `4de9e425` | Candidate: review NF4 PLE, bank bindings, block-FP8 MTP and dedicated template. These change artifact operands/semantics; no checkpoint conversion or source download is authorized by this assessment. |
| Mixed-row KV | `a0d27b22` | Candidate: useful for QSA row densities; validate exact KV publication, prefix and Main/MTP frontiers. |
| Op family organization | `3124dffe` `90d25edd` `7ee63999` `20d3a13f` `1844d861` `4eb2c042` `d53eb7ae` `6733be72` `c012155c` `4366c7b6` `8cc45088` `e6585d15` `ae54c1a9` | Candidate: adopt explicit family ownership and LinearSplit where useful; migrate fork callers, tuning and correctness fixes rather than taking renamed upstream files wholesale. |
| Core memory/execution split | `6a42de35` | Candidate: separate physical backing from execution views while retaining native Windows allocation, device-wide memory accounting and the desktop reserve. |
| CPU/GPU expert execution | `74671a4e` `c18d72db` `610f79e9` `8cf26bb6` `8e3dff94` `c7c36e88` `fddba033` `c996baa8` `7ff78ee8` `545a171a` `17bea0bc` `7e691b0b` | Candidate: important for 5090 Flash-Next feasibility. Port platform/ISA contracts; retain an all-GPU route when the complete selected model and runtime fit. Offload is no longer blanket-deferred. |
| Graph startup calibration | `19367582` | Candidate, high priority: use actual configured graph allocation, bounded recovery and truthful memory diagnostics; preserve NVML accounting, explicit capacity and desktop headroom. |
| PLE preparation pipeline | `8cea711b` `333b4808` `5ac4d9f0` | Candidate: bounded async row preparation and cache can help RAM-limited execution. Adapt Linux io_uring to Windows completion semantics and measure I/O/CPU/latency costs. |
| PLE gate and RMSNorm | `1b50c72d` `569861a3` | Candidate: inspect fused PLE and 10240-wide norm at actual fork call sites; distinguish new format/semantic support from improvements to existing fused paths. |
| NVFP4 and block-FP8 GPU MoE | `69c098bf` `df4ff5fe` | Candidate: compare resident decode, speculative widths and prefill with the fork's NVFP4 bank kernels; block-FP8 expands supported stored operands, with additional memory cost. |
| Bounded JSON string masks | `0a8530d4` | Candidate, first isolated trial: CPU-only grammar change and independent language/schema regressions; applicable to both GPUs without changing model placement. |
| Shared Qwen and context ownership | `9cfd5646` `48d8d185` `e9a7de36` `ee5a5ffa` `4423e0ac` | Candidate: reduce duplicate frontend/context ownership and make complete continuation/KV-prefix lifetimes explicit; preserve fork scoring/readouts, prefix admission policy and pressure recovery. |
| Qwen4Exp integration and cache priorities | `088e8da4` `985121d4` `4f31ad4a` `afe43480` `439e1075` `3444964f` `f8a774f7` | Candidate: adapt into the native architecture rather than wholesale replacing the resident fork implementation with compulsory host backing. Qualify text, Vision, MTP, eager/graphs, scoring, reuse and trace hooks on each route. |

### Merge boundaries and acceptance

Dry merges from the same committed fork baseline give these candidate boundaries.
These are conflict counts for independent previews, not predicted effort or a
count of new failures after an earlier stage has been resolved.

| Upstream boundary | Cumulative incoming commits | Unique unmerged paths | Main concern |
|---|---:|---:|---|
| `f1ace85e` | 24 | 52 | Overlapping Qwen4 Ops, conversion and documentation |
| `6e772ee3` | 38 | 99 | Move fork Ops/callers/tests/tuning into the new family ownership |
| `6a42de35` | 39 | 111 | Explicit memory backing and CUDA execution views |
| `19367582` | 52 | 134 | Windows CPU execution, expert placement and graph-calibrated startup |
| `4423e0ac` | 68 | 157 | PLE I/O, new MoE/grammar, shared context and snapshot ownership |
| `64d10fbf` | 77 | 187 | Reconcile complete Qwen4Exp Text/Vision/MTP and graph composition |

Keep the merge-based sync method. A contained trial can apply an upstream diff in
an isolated checkout for evidence; that is not a cherry-picked sync or a claim
that upstream ancestry has advanced. Record integrated/deferred/reverted decisions
when the actual merges are prepared. Do not create a cosmetic zero-behind merge
that silently drops useful upstream work.

Completion requires the selected design across native Windows and Linux, with
both RTX 5090 and RTX PRO 6000 treated as supported targets. Report unavailable
hardware runs separately; neither upstream 5090 results nor PRO 6000 runs qualify
the other GPU. Use explicit artifacts and select resident/offload baselines and
workloads before measurement:

- Native builds and affected host/protocol tests, including Supervisor and the
  serving extensions. A CPU-only grammar trial does not qualify the full merge.
- Each changed production Op against its independent FP32/FP64 oracle or exact
  codec reference, with independently decoded stored scales and relevant model
  shapes. Preserve defined intermediate/state boundaries.
- Public Engine tests for Qwen3.8-27B and Flash-Next: ordinary/speculative execution,
  eager/graphs, ragged batches, Vision, scoring/logprobs, grammar/tools,
  prefix reuse, Snapshot/Replay, cancellation and resource release.
- Matched whole-Engine measurements at representative prompt lengths,
  cache-hit ratios, concurrency and speculative widths on each GPU. Compare to
  the fork's optimized baseline, with identical operands/configuration for a
  kernel comparison; report artifact/representation changes separately.
  Include TTFT/prefill, decode, complete latency/throughput, MTP acceptance,
  worst cases, VRAM, Host/pinned memory, CPU and I/O costs.
- Offload additionally needs capacity/working-set boundaries, cache-miss and
  streaming behavior, startup/graph OOM recovery, transfer completion and
  desktop-coexistence evidence. Performance and memory benefit remain
  unverified until these measurements exist.

### Contained grammar trial

Upstream `0a8530d4` applies cleanly to an isolated `2b62e8e5` checkout, preserving
the fork's existing MSVC adaptations. Release builds of `ninfer_grammar_test`,
`ninfer_json_schema_test` and `ninfer_regex_choice_test` pass with MSVC 19.51 and
CUDA toolkit 13.3.33 configured; these targets execute entirely on CPU.
All five selected CTest entries pass, including independent Python 3.11.15 JSON
Schema and regex/choice oracles. The baseline also passes the three native tests
and both Python oracles with the corrected environment. The candidate adds
counted-unit/rollback/speculative-mask tests, boundary lengths through 200,
UTF-8/escape checks and a dense-token mask oracle.

The first oracle invocation inherited Python 3.14 and Windows CP1252; Unicode pipe
encoding failed and the run was stopped. An attempted Python reconfiguration
also referenced a transient uv environment that no longer existed. Both setup
issues were corrected with a persistent task-local Python 3.11 environment and
`PYTHONUTF8=1`; the subsequent baseline and candidate runs pass. Existing MSVC
vendor conversion and nodiscard warnings remain. The unpaired Python schema
oracle runs took 3.44 s on baseline and 6.33 s on candidate; they are correctness
runs, not a controlled suite-performance comparison, and the elapsed increase
is unexplained.

A matched, alternating CPU probe comparison passes every independent acceptance
check. For `minLength=256,maxLength=512`, median cold-process/compile/mask time
falls from 94.36 to 22.48 ms (76.2% lower). The three shorter-bound workloads
instead rise by 1.6%, 7.2% and 7.6%; worst median increase is 1.01 ms. These
costs are retained, not dismissed as noise. This is a 257-token byte/EOS probe,
not the production tokenizer, serving TTFT or model decode. See the full
[method and results](../performance.md#bounded-string-grammar-trial-2026-10-19).
Recommendation: carry the candidate into the sync for bounded-string handling,
with the small-case costs and production-vocabulary uncertainty explicit.

Source/history review, dry merges and the contained Windows CPU trial are complete.
The trial was committed as `58cd4222` after implementation authorization. The full
integration, model numerical comparison, model conversion and dual-GPU qualification
remain open. The first source merge is recorded locally; nothing has been pushed or deployed.

Stage 1 carries the fork's FP32-row-scale FP8 input kernels, short-window schedules
and BF16 GDN control operands into the upstream prepared-operand interfaces. The
removed `gdn_gating_proj` and gated-RMSNorm aliases are migrated across native
callers. Independent GDN fixtures add the represented BF16 control words and FP32
row scales; upstream QSA and the fork's block-key indexer retain distinct test names.
The first Windows build exposed stale geometry constants in the moved FP8 output
helper and missing aggregate-template deduction on MSVC; both are corrected.
The Release runtime, GDN control projection and GDN snapshot targets build with
MSVC 19.51/CUDA 13.3.33. Default parallelism also exhausted `ptxas` allocation;
the successful retry used four jobs at below-normal priority. These are build
checks, not desktop GPU qualification. Linker CRT-library conflict warnings remain.
The Colab baseline full build also found
an existing DFlash benchmark using pointer access on the ModelInstance variant;
the same benchmark-only correction is applied to both trees, without changing the
baseline inference implementation.

The first boundary also brings generic paged-NF4 framing/codecs, mixed-row KV
spans, PLE state Ops and the independent upstream HC/QSA Ops into source. The
fork's resident Flash-Next composition continues to use its existing HC, PLE and
block-key QSA routes at this boundary. This does not replace their optimized
implementations or establish a performance gain. The upstream flat
`tools/convert/qwen4_exp.py` is deferred until the native binding/representation
merge: it would otherwise be shadowed by the active fork package of the same
name. The active converter, recipes and representation references stay together.
Generic NF4 encoding support is separate from an advertised runnable NF4 model.
The Linux qualification snapshot initially omitted a newly restored private
header and retained one old replay-record call signature; both were corrected.
Colab's disk then filled while holding two complete build trees and both explicit
artifacts. Link and synthetic-converter I/O failures from that condition are
invalidated checks, with reruns after removing disposable benchmark binaries and
download caches. Hardware/numerical qualification is still in progress.

The converter rerun then exposed an actual integration error: the U4Z8 method's
return was lost when the stored-scale method was added. Restoring it makes all
85 artifact/converter Python checks pass under Python 3.11.17; three CUDA-only
quantizer checks are skipped by the CPU Torch environment. The real-model
baseline also has two explicit prerequisite failures with the selected 27B
artifact: the 35B MoE test rejects its dense architecture, and the DFlash test
requires a missing `dflash` component. Neither is a candidate regression or a
passed qualification of those routes.

At the second boundary, Op-family ownership and plain segmented projections are
migrated. The fork's BF16 vocabulary TopK and LinearAdd profiles remain
under `linear/topk` and `linear/add`; source integration retains those profiles
rather than dropping them during the file moves. Shared operand validation
accounts for the actual BF16/FP32 FP8 scale words. The retained masked D256 KV
form uses the upstream shared writer with fork admission checks; its numerical
and performance acceptance remains pending. The FP8 TMA handoff still counts and
releases every consumer thread after its reads. Linux and Windows builds of
this second boundary pass for the model runtime. Linux CLI/server and Windows
CLI/server/Supervisor build successfully. Six selected Windows host schema,
serving-option and Supervisor checks pass. CUDA arithmetic qualification remains
in progress; these product builds do not establish its result or a speed gain.
The first GPU snapshot passes 35 of 38 selected checks, including its 27B Engine
cases, BF16 GDN control oracle and upstream HC/QSA/norm/PLE cases. All three GDN
input checks abort on the newly represented FP32-scale profile: admission was
extended but backing validation still called the BF16-only validator. This is
an integration failure, not a numerical pass. The first snapshot is corrected
for reruns; the second boundary consolidates both represented scale formats in
the shared validator. Its Linux Engine library compiles; linking the products
also found fork Chat fields still calling the boolean helper removed upstream.
Those fields migrate to the equivalent shared request validator, retaining
their null/default and boolean schema behavior.
The first second-boundary qualification build also exposed a malformed merge of
the TopK fixtures. The complete fork oracle, including Q8, FP8, BF16 and mapped
Q4 heads, is retained under the new test target and passes on Colab G4. The NVFP4
LinearAdd fixture also required its complete shared oracle runner, retaining the
fork's A16/A4 boundaries and graph/ragged cases. All 88 artifact/converter Python
checks pass with CUDA Torch enabled on the second G4.

The selected second-boundary matrix initially passed 26 of 29 entries. The three
failures were masked batched BF16 KV writes missing from the shared writer, an
FP32-scale GDN snapshot losing precision in its short A8 contraction, and a GDN
record fixture hardcoding input width 5120 for the 2560-wide parent. The shared
BF16 writer now handles masked request rows with the existing exact codec oracle;
the FP32-scale convolution route keeps BF16 activations through 32 aggregate
columns; the fixture follows its actual parent width. All affected GDN/KV checks
pass after correction. Performance of the convolution fallback is unmeasured.

The first complete Flash-Next candidate run also failed MTP batch target parity,
although its other cases passed. The merge had replaced the fork's fixed paired
split-8 control reduction with token-dependent schedules. Restoring the fixed
reduction makes the real-model parity case pass, and an added exact shared-column
regression passes for BF16 and FP32 controls over decode, speculative and prefill
widths. Control accuracy remains checked independently in FP64. Its capacity test
now verifies the entire interval instead of assuming the largest extent needs no
scratch. The original fork baseline passes all 24 Flash-Next real-model cases.

The Core boundary (`6a42de35`) is adapted with explicit physical Device tags,
DeviceBuffer backing, non-owning MemoryArena spans and borrowed CudaExecutionView
operands across the fork's native routes. NVML device-wide reserve enforcement
remains at physical allocation, and blocking synchronization remains the default.
Windows CLI/server/Supervisor builds and four selected native host memory/API
tests pass. The complete Linux CLI/server/test build passes; its 174-entry CTest
run and full real-model rerun are in progress. Earlier incomplete BF16 Linear and
FP8 SwiGLU fixture merges, remaining pointer/view migrations and retained stream
signatures were caught and corrected during compilation. Independent fork shape,
BF16 head and graph cases are retained with the shared mathematical runners.
This is source/build evidence, not full qualification.

The Colab hosts are RTX PRO 6000 Blackwell **Server Edition**, driver 580.82.07,
CUDA 13.3.33 and Python 3.11.17. They are not the workstation card or an RTX 5090.
The resident artifacts are pinned 27B NVFP4 and fork mixed Flash-Next v3 inputs.
No matched inference speed comparison, full-model offload result or physical
RTX 5090 qualification has been established by this sync yet.

As a separate baseline for later ports, upstream `64d10fbf` passes 14 selected
CPU topology/executor, asynchronous read-queue, expert-cache, NF4 and CPU MoE
checks on Linux with a Colab RTX PRO 6000 Blackwell Server Edition, CUDA 13.3
and Python 3.11.17. Its 71 artifact/converter checks pass with Torch 2.14.1+cu130,
including the CUDA quantizer cases. This is upstream primitive qualification on
that host, not integration into the fork or a full-model offload measurement.

## Upstream through `bace20dc`

Everything upstream through `bace20dc` is integrated as the fork line's base, including the changes
the pre-v3 fork had ported selectively (the DFlash2 closure and state fixes `b8786751`, `03177b91`,
`e51b585c`; `b88c0f6f`; materialization budgets `d4929686`; the MoE L2 hints `ce954918`,
`7f14d963`; `9f0575bb`) and those it had deferred (real Jinja templates, v3 artifacts, shape-owned
dispatch, the Q4/Q5/Q8 tuning series). The review of the last 20 commits (`6cc95cc5..bace20dc`):

| Upstream | Subject | Verdict |
|---|---|---|
| `8eaed538` | preserve literal content in chat templates | Integrated: frontend correctness on the Jinja path |
| `bb844c43` `beedffa0` `d3c125ed` `5b4303c0` | Q4 dense/SwiGLU dispatch tuning | Integrated: groupwise-int routes; production is NVFP4 |
| `1d8587bc` | W4A4 activation scales one tile per TMA request | Integrated; measured with P1 below |
| `05507ab0` then `c4ae8a9c` | approximate SiLU, then accurate SiLU restored | Integrated; net result is accurate SiLU |
| `5f5fccab` | W4A4 TMA takes a partial last M tile | Integrated; measured with P1 below |
| `028eb61e` | predicated Q8 GEMM cache policy | Integrated; affects W8 DFlash2 drafter routes |
| `dc58675f` | Q5 routed-down Rows2 window | Integrated: 35B MoE only |
| `f9c4a04b` | state-cache working-set bench scenarios | Integrated |
| `cb30e070` `a9a0d10a` `b39de4d5` `f76e19c0` `9e163eee` `594930e7` | Q4/Q5 A16 routes | Integrated: groupwise-int only |
| `4c0fe48a` then `bace20dc` | blocking sync, then configurable `NINFER_CUDA_SYNC` with a spin default | Integrated with a fork divergence: the default is `blocking` (below) |

Upstream `ee9d5192` (token-fast W4A4 rasterisation, unconditional) is integrated on every device. The
pre-v3 fork had gated it to the RTX 5090 after a 7,680-token prefill regression on the RTX PRO 6000
(741.4 to 749.9 ms, September 10, older engine and configuration). On v3, with the tiled scale fetch
of `1d8587bc`, a weight-fast measurement build prefilled the same-size probe in 678.2 ms against
683.4 ms for token-fast: inside the round-to-round drift and with inconsistent sign across rounds, so
the device gate (fork `db1a3694`) is not carried
([measurement](../performance/rtx-pro-6000.md#v3-port-against-the-previous-release-build-2026-09-28)).

## Upstream `bace20dc..e31bc99b` (merged September 28, 2026)

The fork line merged upstream `e31bc99b` in `e2a149f1`, the first real merge, so the merge-base now
records the reviewed point. The merge commit holds only the three conflict resolutions: upstream
moved `nvfp4_w4a4_tma.cuh` to `nvfp4_a4_tma.cuh`, and the fork's 64-byte descriptor alignment moved
with it; the GDN Replay Record and Replay Fold tests keep the fork's non-`constexpr` scale. Two
follow-ups made the merged tree build and run on the fork's surfaces: `24e04e99` gives upstream's
new BF16 TMA descriptors the same 64-byte alignment (MSVC error C2719), and `267a201a` routes the
fork's BF16 `[248320,5120]` head (OrcaRouter) through the unified BF16 schedules of `[14336,5120]`,
since the old per-shape templates are gone.

In the 27B production artifact, NVFP4 serves MLP layers 0–55; FP8 serves every attention and GDN
projection, MLP layers 56–63, the output head and the embedding; Q8 serves MTP and DFlash2; Q4, Q5
and Q6 serve Vision, and Q4 the optimized proposal head used by `--lm-head-draft`.

| Upstream | Subject | Verdict |
|---|---|---|
| `229c1832` | unify Q6 templates, add sliced-K MMA | Integrated: Vision patch embedding; Q6 Linear oracle test |
| `42614c0e` | unify Q4 schedules, tune sliced-K dispatch | Integrated: Vision and the optimized proposal head (in every MTP decode); Q4 Linear, LinearAdd and LinearSwiGLU oracle tests |
| `fc62790a` | unify Q5 templates, tune sliced-K Linear | Integrated: Vision; Q5 Linear and LinearAdd oracle tests |
| `502cd9d6` | unify Q8 templates, tune sliced-K schedules | Integrated: MTP and DFlash2 drafter; Q8 Linear, LinearAdd, LinearPair and LinearSwiGLU oracle tests, `dflash2_real` |
| `5d08cba8` | unify FP8 templates, preserve FP32 SwiGLU fusion | Integrated: attention/GDN projections, late MLP, head; FP8 A16/A8 Linear, LinearAdd and LinearSwiGLU oracle tests |
| `fc3993d8` | unify NVFP4 templates, add A16 MMA routes | Integrated with the 64-byte TMA alignment carried in the merge: MLP layers 0–55; NVFP4 A16/A4 Linear, LinearAdd, LinearSwiGLU, attention- and GDN-input oracle tests |
| `ecbc3357` | expand BF16 templates, unify epilogues | Integrated with `24e04e99` and `267a201a`: the OrcaRouter head (the production artifact's decode runs no BF16 Linear kernel); BF16 Linear (including `[248320,5120]`) and LinearAdd oracle tests, OrcaRouter real-model tests |
| `0784e76f` | two-stage GDN chunked path | Integrated: every 27B prefill (48 GDN layers); GDN, Replay Record and Replay Fold oracle tests |
| `619e3f4c` `6d333ce0` `d4ea63ea` `71a1cb0e` | KDA recurrent, batch and chunked paths | Integrated, not exercised: no fork model uses Kimi Delta Attention; its oracle test passes on MSVC and the PRO 6000 |
| `b24a439f` `2ddef207` | reporting and completion rules | Integrated into AGENTS.md beside the fork's upstream-ports rule |
| `e31bc99b` | Linear guidance, Q4 performance report | Integrated (documentation; the report is upstream's RTX 5090 data) |

Qualification on Windows (MSVC 19.51, CUDA 13.3, `sm_120a`, RTX PRO 6000, driver 616.92):

- Full CTest, 138 tests: 129 passed, 9 skipped (artifact- or source-gated), 0 failed. The pre-merge
  build (`b84c4d86`) had 137 tests: 128 passed, 9 skipped, 0 failed. The new test is KDA's.
- Every NVFP4, FP8, BF16 and Q-format Linear, LinearAdd, LinearPair and LinearSwiGLU oracle test,
  the attention- and GDN-input projection tests, and the GDN, Replay Record, Replay Fold and KDA
  tests pass against their independent oracles.
- Real-model tests on the v3 production artifact give the same results before and after the merge:
  loading (MTP with Vision, DFlash2, scoring), causal scoring, reasoning features, the Vision
  workspace, `dflash2_real` (K=15 and K=7 at 8 rows) and twelve `prefix_real` scenarios pass; the
  default `prefix_real` run stops at the known Host-restore check (below). On the OrcaRouter artifact, loading, causal
  scoring, reasoning features and stream observations pass.
- Production-flag A/B against the previous release build, clean rounds: 7,680-token
  prefill 663.4 vs 689.7 ms (−3.8%), 256-token MTP decode 149.1 vs 148.5 tok/s (equal within
  noise), with the same MTP acceptance
  ([measurement](../performance/rtx-pro-6000.md#upstream-e31bc99b-merge-against-the-previous-release-build-2026-09-28)).

## Upstream `e31bc99b..d44ab584` (merged September 29, 2026)

Branch `sync/upstream-d44ab584`. The merge commit `d29866c9` holds only two conflict resolutions,
both in the Program's prefill context. Upstream `4201b5d2` binds DFlash prefill controls per chunk
(a `DFlashPrefillIngress` with the chunk's KV table row, in place of the shared decode ingress), and
the fork had appended its first-token logits capture and first-token and prompt readouts
(`737b570a`, `f290c8e7`) to the same `PrefillContext`. The resolution keeps both, upstream's fields
first: `program/context.h` declares the union, and `program/prefill.cpp`'s `advance_prefill`
initialises the DFlash row as upstream does (0, rebound per chunk) and keeps the fork's readout
wiring. The other `PrefillContext` initialisers (causal scoring, forced-token append) merged
cleanly and match the field order. Follow-ups: `183cdca6` gives upstream's new FP8 TMA descriptors
the fork's 64-byte alignment (MSVC error C2719 in every FP8 Linear, LinearAdd, SwiGLU and
attention-input unit; Linux code unchanged), and `5482fd99` reverts `1cfdb4d6`.

In the production artifact, FP8 KV makes the FP8 causal attention routes the production attention
path; FP8 serves every attention and GDN projection, MLP layers 56–63 and the output head; NVFP4
serves MLP layers 0–55. The `nvfp4full` profile pairs with NVFP4 KV on an RTX 5090.

| Upstream | Subject | Verdict |
|---|---|---|
| `23b0997d` `98ba2dac` | reorganize and tune BF16 causal attention; stabilize its graphs | Integrated: BF16 KV (not a production configuration); attention oracle test (all KV dtypes), `prefix_real` attention scenario with BF16 KV |
| `4e8939d6` `5a15a166` | reorganize and tune FP8 causal attention; unify its graphs and query tiling | Integrated: the production FP8-KV attention; oracle test, `prefix_real` attention with FP8 KV (MTP3 and MTP5), G4 A/B |
| `20a36378` | organize and tune INT8 causal attention | Integrated: not a production KV; oracle test, `prefix_real` attention with INT8 KV |
| `1192ad76` | organize and tune NVFP4 causal attention | Integrated: the NVFP4-KV attention (`nvfp4full` profile); oracle test, `prefix_real` attention with NVFP4 KV, G4 `nvfp4full` A/B (neutral) |
| `a637f28f` | organize and tune K8V4 causal attention | Integrated: not a production KV; oracle test, `prefix_real` attention with K8V4 KV |
| `1737ca11` | share causal attention primitives | Integrated (refactor of the five above) |
| `a012e2bc` | align attention qualification and engine graph planning | Integrated: graph profiles and startup planning; the nvfp4/k8v4 attention CTest aliases fold into the one attention test; every `prefix_real` scenario, G4 A/B |
| `582c9a8f` | varied benchmark inputs, restored mutable operands | Integrated, not exercised (Op benchmarks are not built by the fork); `bench_fixtures` test passes |
| `909fb087` `344d69b8` `7489500d` `b3f018ab` `7ede9b44` | FP8 Linear TMA split-K and schedule tuning at `[34816,5120]`, `[14336,5120]`, `[16384,5120]`, `[5120,6144]`, `[5120,17408]` | Integrated with `183cdca6`: the production FP8 projections and late MLP; FP8 A16/A8 Linear oracle tests; the series brings most of the 7,680-token prefill gain |
| `40bfe7dc` | FP8 fused projections (attention/GDN input, LinearAdd, SwiGLU) with TMA split-K | Integrated: FP8 LinearAdd, LinearSwiGLU, attention- and GDN-input and conv-snapshot/record oracle tests |
| `7f6aafed` | split-KV prefill for FP8 and K8V4 KV | Integrated: long-context prefill with FP8 KV (−19.5% at 61,625 tokens); oracle test, G4 A/B; device memory unchanged at `--prefill-chunk 2048` |
| `c1c48a6a` | configurable KV dtype in the serve benchmark runners | Integrated, not exercised (upstream's benchmark tooling) |
| `d23835c1` | Qwen3.8 FP8 KV serving results | Integrated (documentation; upstream's RTX 5090 data) |
| `84cf93e4` | native FP8-to-BF16 conversion (CUDA 13.2+) | Integrated: exact; neutral on G4 decode (217.5 vs 217.7 tok/s with and without it); FP8 A16 oracle tests |
| `1cfdb4d6` | native NVFP4 A16 decoding (CUDA 13.2+) | **Reverted** (`5482fd99`): exact, but the production decode on the RTX PRO 6000 G4 falls from 230.9 to 217.7 tok/s (−5.7%) with it, prefill unchanged; the effect on the RTX 5090 is unmeasured and one build serves both devices |
| `4201b5d2` | bind DFlash prefill controls per chunk | Integrated through the merge resolution: `dflash_prefill_real` (new upstream test) and `dflash2_real` at K=15 (8 rows) and K=7 with FP8 and NVFP4 KV pass |
| `d44ab584` | extend grouped small prefill to every KV dtype | Integrated: attention oracle test, G4 A/B |

Qualification:

- **Windows** (MSVC 19.51, CUDA 13.3, `sm_120a`, RTX PRO 6000, driver 616.92): full CTest, 138 tests: 128 passed, 10 skipped (artifact- or source-gated),
  0 failed. The pre-merge build had 138 tests with 129 passed and 9 skipped. The merge removes the
  two attention aliases (`--nvfp4-only`, `--k8v4-only`; the main attention test now covers all
  five KV dtypes), and adds `bench_fixtures` (passes) and `dflash_prefill_real` (skipped without an
  artifact). The attention test passes against its FP64 oracle for BF16, FP8, INT8, NVFP4 and K8V4
  KV, as do every FP8 and NVFP4 Linear, LinearAdd and LinearSwiGLU test, the attention- and
  GDN-input projection tests, the KV append tests and the speculative-round and masked-block tests.
  The run was repeated on the tip with the revert.
- **Real-model tests on Colab G4** (Linux build of `183cdca6`, `NINFER_TEST_ARTIFACT` = the
  production artifact from Hugging Face): loading (MTP, Vision, optimized proposal head), causal
  scoring, reasoning features, `dflash2_real` (K=15 at 8 rows: 21 of 23 drafted tokens accepted;
  K=7 at 2 rows with FP8 and with NVFP4 KV: 20 of 20), `dflash_prefill_real` (DFlash2), the
  `prefix_real` attention scenario with each of the five KV dtypes (MTP3, and FP8 with MTP5), and
  the twelve other `prefix_real` scenarios run one by one all pass. The default `prefix_real` run
  stops at the known Host-restore check with the byte-identical message and counters recorded on
  the pristine base and the previous merge (open question below).
- **Speed** (G4, production flags, alternating arms): the tip prefills 10.5% faster at 7,680 tokens
  and 19.5% faster at 61,625 tokens and decodes 1.8% faster than the previous release build (`28c40898`); without the
  revert the merge decoded 4.0% slower. The `nvfp4full` configuration (`nvfp4full`, NVFP4 KV, MTP3)
  is unchanged within 0.2%, with identical device memory
  ([measurement](../performance/rtx-pro-6000.md#upstream-d44ab584-merge-against-the-previous-release-build-2026-09-29-colab-g4)).

## Upstream `d44ab584..81c8ce09` (October 8, 2026)

All 44 commits are merged from `origin/master` at `81c8ce09`. The sync adopts the upstream
preemptive runtime, with request-owned output/grammar state and Snapshot/Replay recovery.
The prior non-preemptive admission planner and its unsettled-StateImage workaround are
superseded together. The experimental hybrid scheduler remains separate; this merge makes
no claim of a latency or throughput improvement over the previous fork.

| Upstream | Change | Disposition |
|---|---|---|
| `a667efdd` `417eb3d6` `e621c7d6` | Device-SM-derived RoPE, normalization, MoE and attention launches | Integrated for the PRO 6000 as well as upstream's 5090 |
| `064965c7` `75a89050` `b9114396` `a8e212ac` `911d34db` | Explicit KV publication streams, cleanup synchronization, context replacement, preemption, preparation costs and cache-source preservation | Integrated; native Flash-Next storage, transactions, replay and MTP migrated to these contracts |
| `f854788b` `c772812b` `624dcdd4` | TTFT workloads, diagnostics, timing quantiles and contract documentation | Integrated |
| `abb7f14f` | Prometheus runtime/request metrics | Integrated alongside fork admin telemetry; Supervisor controls now use the shared host-context byte budget |
| `68c54356` | Preserve cache boundaries through template trimming | Integrated |
| `7e2973ee` `08902f73` `eb6696ae` `41e50d0d` `8ffa3131` `2734a56e` `81c8ce09` | XGrammar CPU core, GBNF, JSON/schema, constrained tools, choices, regex, composition, tuple schemas and bounded numbers | Integrated; old fork structured-output adapter removed; native Flash-Next MTP uses per-position target masks |
| `a643abcd` | Maintainer guidance | Integrated with fork contracts |
| `35e9b5c8` `04ded76f` `8f0aa859` `58ab3f22` `cd521ab7` | Five Q8 Linear shapes at K=2560/6144 | Integrated |
| `471924b0` `f58e32e0` `714c5149` `bcdcbd45` `8beb4cdd` `16bdb491` `2553e26e` `cf91c818` `07e1f8c3` `d0f91cd9` `070fa61a` | Eleven BF16 Linear shapes | Integrated for wide prefill; fork narrow full-vocabulary/square reductions retained through 48 columns after the new dispatch failed the existing Flash-Next target-parity gate |
| `7971ff18` `c02a07b4` `dd73c88e` `9879d052` `a64b5eea` `b21780f3` `15cba227` | Seven BF16 Vision/merger shapes | Integrated; supersede the fork's duplicate Vision shape file |

The fork retains desktop reserve and optional concurrency clamping, blocking CUDA synchronization,
serving logprobs/scoring/System One, Supervisor, and both native model packages. Active and paused
requests participate in quiescence. Request-owned prompt readouts and reasoning features survive
lane changes; restore rebinds device readouts and reinstalls sampling counts. Candidate-logprob
readout supports the upstream per-column grammar masks and excludes padded speculative columns.
Flash-Next replay preserves native QSA/GDN/PLE and continuation state, with its MTP KV frontier
one token behind the target; it does not use the Qwen3.5 MTP bridge.

MSVC adaptations use exact wide-product comparison, saturating prefill-cost arithmetic and exact
decimal MiB parsing without `__int128`; XGrammar receives the MSVC unreachable marker. These
adaptations preserve the Linux arithmetic semantics. The public header now includes `<array>`;
KV-directory ownership checks use the C++20-supported `use_count()` API. Supervisor pressure and
reuse displays now consume actual preemption/spill and root/checkpoint telemetry; occupied Host
bytes already include reserved bytes and are not added twice.

Qualification uses a Colab G4 RTX PRO 6000 Blackwell Server Edition (96 GB), CUDA 13.3.73,
GCC 13.3 and Python 3.11.17. The explicit artifacts are Qwen3.8-27B NVFP4 v3 and the native
Qwen3.8-Flash-Next mixed v3 artifact, including Vision and MTP. Native Windows verification uses
MSVC 14.51, CUDA 13.3, Release `sm_120a`, and the LGPL FFmpeg bundle. Windows builds run below
normal priority; GPU execution for this sync is on the G4, not the shared desktop.

- Linux/CUDA and native Windows full builds pass. Eleven focused Windows CPU tests cover public
  types, logprobs, serving schemas/options, telemetry and Supervisor. Python 3.11 syntax checks
  pass for the 24 changed Python files. The existing Windows CRT linker warning remains.
- The 158-entry G4 CTest run initially had six failures and 17 missing-artifact/source skips.
  Five failures were missing `jsonschema` dependencies or stale schema-adapter assertions;
  the focused rerun passes. The sixth was a superseded duplicate Vision BF16 fixture outside
  upstream's supported patch/merger domains. The adopted independent BF16 oracle covers those
  supported shapes and rejects invalid domains; its full rerun passes, including after restoring
  narrow decode dispatch. This is a full run plus affected reruns, not a single green full run.
- Qwen3.8-27B grammar (MTP/DFlash2), constrained tools (MTP, Snapshot and Replay), causal scoring,
  reasoning-feature readouts, and the complete prefix suite pass. Native transaction tests for
  ordinary, MTP and DFlash2 check exact ledger occurrence
  counts after lane rebinding/replay, preserved prompt readouts, and resumed sampled/candidate
  logprobs against independent FP64 normalization of the actual target BF16 column.
- Public pressure tests cover two requests with 192-token prompts, 256 output tokens, 128-token
  prefill chunks and a 512-token KV pool. Replay, 512-MiB Host Snapshot, paused cancellation and
  replay cancellation pass for 27B ordinary/MTP/DFlash2 and Flash-Next ordinary/MTP; constrained
  Flash-Next MTP passes the same cases. Checks include penalties, request-specific candidate IDs,
  durable prompt readouts, stream/metric accounting and resource release. The 27B MTP result
  initially included intermittent prompt-readout comparison failures; their FP8 TMA cause and
  the subsequent qualification are recorded below.
- Flash-Next passes all 21 cases across the final full run and one focused fixture rerun:
  ordinary/MTP text, graphs/eager, ragged batches, context spill/reuse, structured output,
  logprobs, causal scoring/hidden readout, chunk invariance, image/video and long concurrent
  reuse. The full run passed 20 cases and rejected the correct red answer `#FF0000` because the
  image fixture required the word `red`. Accepting that exact RGB representation makes the
  focused image/reuse/video case pass. This is not a new numerical acceptance tolerance.

Failures resolved during qualification include a native Flash-Next first replay permit using
`E` instead of its MTP backend's `E-1` frontier; invalid continuation-tail copying from a scoring
buffer; padded MTP candidate-readout columns; and duplicated response-format parsing. Tool-bearing
prefix fixtures now honor the adopted default-EOS constraint contract. A newly added native test
also needed the ordinary backend's implicit one-token row-count convention.

Targeted CUDA initialization checking identified a whole-frame MTP output transfer containing
uninitialized unused K/C array tails. Live outputs were written and consumers respected their
row/count bounds; these tails are separate from prompt-readout storage. Fixed-size output frames
are now initialized once at startup for both native packages. The full targeted MTP Replay
`compute-sanitizer --tool initcheck` rerun passes with zero errors; the initial run reported
4,045 accesses to those undefined tails. The separate prompt-comparison failure came from the
FP8 projection path described below.

The first Flash-Next run passed 20 of 21 cases. Its target-parity failure was a 0.25-nat first
difference at token 84, reproduced by ordinary B=8 as well as MTP K=1/3/5. Restoring the fork's
matched narrow BF16 reductions removes that failure without changing the 0.05-nat acceptance gate;
upstream's wider prefill schedules remain. No end-to-end performance improvement is claimed.

An initial added recovery check compared generated tokens/logprobs with sequential execution.
The first differences were on requests that were never preempted (27B ordinary token 82,
MTP/DFlash2 token 131; Flash-Next ordinary token 42), so that check confounded recovery with batch
arithmetic. The replacement checks per-request token/readout association, distinct candidate IDs,
probability normalization and durable prompt values, alongside the native actual-column oracle.
It does not claim exact generated-token equality across batch shapes. Original failed runs remain
part of the qualification record.

The unchanged 0.002-nat prompt-readout comparison failed intermittently in 27B MTP Replay,
including the sixth run of a later bounded repetition. Sequential fresh prefill reproduced it
with and without graphs. Captures showed changing hidden values while FP64 normalization of the
actual BF16 logits agreed with the readout kernel. The first divergence was a 32-row stripe in
the first token of an FP8 GDN projection tile, already present in its FP32 accumulators.

The existing FP8 TMA pipeline released staged inputs through one lane per consumer warp.
Every consumer now contributes its own release arrival, and the empty barrier counts all those
readers before the producer can reuse the stage. An isolated test alternating two identical
resident weights reproduces the original defect with both real and synthetic operands; simply
repeating one hot weight did not. Reverting the fix reproduces it again at iteration 1,371.
The selected handoff passes 16,384 alternating-weight repetitions for each operand set and
256 real-model requests with exact duplicate-projection comparisons. A full-consumer CTA barrier
also passed but was unnecessary once every reader supplied its own release edge. The regression
retains the independent mathematical oracle and adds 4,096 complete-output weight switches.
An initial fixture build used an incompatible byte-buffer helper overload; the direct byte
preservation check fixes that compilation error.

Final production builds pass on Linux and MSVC. All nine affected FP8 Op suites pass, including
the new repeated-weight regression. Another 256 fresh-prefill requests with graphs enabled have
no prompt-readout mismatches, and all 12 MTP Replay repetitions pass. The four public pressure
scenarios pass again for 27B ordinary/MTP/DFlash2, Flash-Next ordinary/MTP and constrained
Flash-Next MTP. Two initial Flash-Next rerun commands omitted its required full proposal head and
were rejected before inference; the correctly configured reruns pass. Targeted TMA `synccheck`
and `racecheck` report zero errors and zero hazards. The focused timing distributions and their
limitations are recorded in
[FP8 TMA qualification](../performance.md#fp8-tma-staged-input-handoff-2026-10-08).

Windows GPU execution, end-to-end speed changes, and desktop coexistence on this revision are
unmeasured. G4 correctness evidence does not establish deployment or a workstation speed gain.

Historical qualification in later sections describes its named revisions, not this runtime.

## Fork features carried onto v3

Each group was transplanted onto the v3 structure as coherent commits naming their fork provenance.
Fork SHAs are on `research/qwen4-flash-next`.

| Group | Fork source | Fork-line commits | Notes |
|---|---|---|---|
| Native Windows/MSVC build | `3ca81ca8` `5a94cd1c` `0c2efc02` `11dcf0e6` `534ec75b` `d2289abf` | `173948fb` | FFmpeg/libcurl from `FFMPEG_ROOT`/`CURL_ROOT` (LGPL default), `/utf-8`, wide multiply for `__int128`, Windows file I/O, `alignas(64)` NVFP4 TMA descriptors, Windows test fixes, v2-to-v3 upgrade on Windows (`03b36e5c`) |
| Tool-call robustness | `b0c40582` `d45b1871` `b802e911` | none | Superseded by upstream's parser: schema-mismatch arguments pass as text, fallback reasons are logged |
| Serve protocol and sampling | `8264394c` `b137af03` `bb88a776` | `21e09cb3` `1b872d0b` `f9800e26` | top_k clamp, prefix discovery on by default, token masks and repetition penalty |
| Admin, telemetry, robustness | `7fc96721` `f704502a` `6a181abf` `00ad2b86` `f426d2c4` `2f375231` `3400f9c9` `039bef66` `ff20cd06` | `17e27079` | `/admin/vram`, `/admin/stats`, `/admin/quiesce`, `--api-key-file`, client attribution, tool-block digest, fatal exit, telemetry that never waits on execution |
| Memory sizing, desktop reserve | `9bf5e8b8` `5c23fe2e` | `57a277c9` | NVML device-wide sizing, `--desktop-reserve-gib`, slack floor |
| Prefix reuse under a full pool | `bb7b7305` `2b75ed5f` `aec32ee0` `f26ab57d` `529f85b8` `a29f97e2` `d2982875` | `352958d5`, clamp removed in `1c390ca6` | Observations survive consume-and-republish, newcomer protection, read-only retention, idle flush |
| Structured output | `bb7b7305` `2cbdb2b6` `bb88a776` | `ff78ceae` `f9800e26` | Originally XGrammar JSON object/schema and required tools; superseded by upstream OutputSession and all-backend per-column masks in the October 8 sync |
| Token logprobs, `/v1/score` | `f596a68e` `2c307887` `da87a3f5` `c4288317` `a0b43ad4` `05797621` `3181627f` `e17813cf` `d49a8e0c` `282f013c` | `3bbb06fa` `737b570a` | `candidate_logprobs` Op, device readout, prompt positions, read-only participation |
| TypeSafe System One | `e20e7e23` `147370d7` `ff20cd06` `87812bc8` | `1833011e` | Jev drop-in contract |
| Reasoning feature readout | `15f0c5aa` and the collector at `87812bc8` | `f290c8e7` | `capture_reasoning_features`, `ninfer-reasoning-collect` |
| Hidden row export | fork-native on `research/decision-head` (October 2026) | pending | `CausalScoreReadout::capture_hidden_rows` on the scoring route, `ninfer-hidden-export`; training readout for the decision head plan |
| OrcaRouter NVFP4 | `91ce2f2c` | `e35b663d` `9a9a1823` `74c5343f` `7130a888` | BF16 `[248320,5120]` Linear and LinearTopK, Qwen2-style tokenizer resources, conversion recipe (re-converted, not upgraded) |
| Supervisor, Windows app, installer | SUP and W2 commits, `bbe3e16e` | `168bdf12` `fc9a1ebe` `e92c2078` | The model catalog reads the v3 header and `metadata.name`; a v2 artifact is listed as needing the upgrade |
| Arcade, JevBench, router, probes | ARC, JEV, RTR, BEN commits | `a1f8b2d9` `6dfd01b8` `7c8555cb` | |
| Docs, model card | DOC commits, `97200f2b` | `174fdb87` `b80c497b` | Fork README; the OrcaRouter card describes the published v2 artifact |

The port missed nine documents, which were carried unchanged on 2026-09-28 (only links to moved
v3 paths were updated): the research records `docs/research/jevbench-qwen-intelligence-dossier.md`,
`learned-reasoning-router.md`, `qwen3.8-27b-decision-study.md`,
`qwen3_8_27b_derivative_artifacts.md` and `r610-cuda-tile.md`; the Supervisor's design-system and
product documents `DESIGN.md` and `PRODUCT.md`; and the demo design sidecars
`docs/decide-demo.DESIGN.md` and `docs/dual-purpose.DESIGN.md`.

The DFlash2 residue of `ddeeec19` and the old all-constrained width-one path are not carried.
The October 8 sync uses upstream context reservations and per-column speculative grammar masks.

## Adapted from other forks

### cometkim/ninfer `nvfp4full` weight profile

Status: **integrated as a conversion recipe; not qualified for production**
(September 28, 2026).

| Item | Value |
|---|---|
| Source | [cometkim/ninfer](https://github.com/cometkim/ninfer) (Apache-2.0): branch `feat/qwen3.8-nvfp4full` at `ac8e0b75` (recipe, `nvfp4_maxabs` encoder and tests over upstream `1d8587bc`), and the v2 line at `55152a4f` (`calibrate_nvfp4full.py`, `verify_nvfp4full.py`, fork artifact document section 14) |
| Fork-line commits | `3db1caee` recipe, encoder, calibration and verification; `07085988` the BF16-reference distribution readout used to qualify it; `0f25f279` the Linux build fix it needed |
| Artifact | `qwen3_8_27b_nvfp4full_dflash2.ninfer` (local, `broad-v1` calibration) |

What changed in the adaptation:

- The recipe is an official recipe, `qwen3_8_27b_nvfp4full`, beside `qwen3_8_27b_nvfp4`; the fork's
  shared profile helper and explicit parent grouping are gone because `nvfp4_maxabs` is a built-in
  method that the default packing groups accept.
- The DFlash2 companion is Q8 (the upstream schema), not the fork's NVFP4-encoded module, so no
  fork runtime is needed. Text, MTP and Vision need no runtime change.
- Calibration loads the whole BF16 model instead of streaming layers. The fork's ten-document corpus
  is kept as `cometkim-v1`; the recipe's committed calibration is `broad-v1`, which adds pinned public
  text and rendered chats. With the same corpus, 64 of the 135 divisors are bit-identical to the
  published fork artifact's and the rest within -2% to +21% (different BF16 forward paths).
- Verification reads the v3 artifact and compares object payloads with the production artifact:
  the 112 imported MLP parents and their Use divisors are production's words.

Qualification (Colab G4 and the workstation, [measurements](../performance/rtx-pro-6000.md#qwen38-27b-nvfp4full-against-the-production-profile-2026-09-28)):
the profile is 2.95 GiB smaller, prefills 22-26% faster and decodes 9-13% faster, with equal MTP
acceptance, but it fails the quality gate set before the full scoring (mean KL to BF16 at most 1.25x
production's, top-1 agreement at most 1 point lower): KL 1.56x, top-1 2.8 points lower. GDN
projections cause most of the shift; weight-only NVFP4 (A16 activations) halves the KL increase but
still fails. Of the
narrower allocations tried, only NVFP4 on MLP 56-63 alone passes (KL 1.09x, top-1 0.81 points lower,
0.73 GiB smaller); NVFP4 on GDN layers 8-55 misses the top-1 bound by 0.07 points. Those variants
were produced with recipe overrides and are not committed recipes.

## Deliberate divergences from upstream

| Behaviour | Upstream | Fork | Reason and evidence |
|---|---|---|---|
| CUDA synchronization default (`300ddb9f`) | `spin` | `blocking` when `NINFER_CUDA_SYNC` is unset; the variable still selects `spin`, `yield` or `auto` | Shared desktop. Production-flag A/B on the RTX PRO 6000: 7,680-token prefill 681.0 vs 683.4 ms, decode 152.9 vs 148.4 tok/s (medians, within noise), CPU during decode 0.03 vs 0.96 core ([measurement](../performance/rtx-pro-6000.md#v3-port-against-the-previous-release-build-2026-09-28)). Igor, 2026-09-28 |
| Dense non-thinking presence penalty (`92ad4c47`) | `1.5` | `0`; MoE keeps `1.5` | Parity with the pre-v3 27B package, which used 0 |
| Chat Completions `repetition_penalty` | accepted only at neutral `1` (`repetition_penalty_not_supported` otherwise) | forwarded to the shared native sampler (`translate.cpp`), matching Responses and `--repetition-penalty`; positive finite FP32 values accepted, omitted/`null` inherits server default, explicit `1` overrides it | Removes the neutral-only Chat adapter guard without altering the sampler kernels or `logit_bias` policy; see [serving contract](../serving.md) |
| `preserve_thinking` server default (`3cb5e718`) | unset, so the Qwen3.8 template keeps returned closed-turn reasoning | `false` unless a request or `--preserve-thinking` asks | Parity with the pre-v3 fork (Igor, 2026-09-28) |
| Unsupported reasoning effort | passed to the chat template, whose `raise_exception` comes back as HTTP 400 `invalid_prompt` on `messages` with the interpreter's source trace | checked before rendering against the efforts observed from the loaded template at startup: HTTP 400 `reasoning_effort_not_supported` on the effort field, listing the supported efforts; template errors carry no trace | Restores the pre-v3 fork contract (`8264394c`) on Chat Completions, Responses and Anthropic Messages; the protocol vocabulary is unchanged |
| Continued final assistant turn (`737b570a`) | rendered without a think block | rendered behind the empty think block the generation prompt carries (thinking off) | `/v1/score` text form and assistant prefill are conditioned like a generated answer |
| Request model names (`d17f6a52`) | the public model id only | `--model-alias NAME` (repeatable) adds names that `GET /v1/models` lists; every server also accepts `default`; responses report the public id | One client configuration keeps working across artifacts and renamed ids. Added 2026-10-11 |
| Chat Completions `allowed_tools` entries (`d17f6a52`) | flat `{"type":"function","name":...}` only | also OpenAI's documented `{"type":"function","function":{"name":...}}` | The documented shape returned HTTP 400 `function name must be a string`; worth offering upstream |
| Routed-expert statistics and trace | no routed-expert observation | `--expert-stats` / `--expert-trace DIR`: the NVFP4-bank `sparse_moe` optionally publishes its top-10 selection, the `qwen4_exp` Program mirrors it per executed unit, and the server keeps live counts (`GET /admin/experts`) and writes `.nxtr` traces with request-log ids | Measures expert-activation skew on real traffic for an expert VRAM budget (keeping only part of the routed experts resident). Off by default; startup reserves the trace slices only when enabled. Op test checks the published ids against the FP64 oracle selection; Engine real cases check record shape, tags, positions and unchanged greedy output |
| Engine-discovered shared prefixes, intra-message divergence discovery, and single-flight warming (`493b78c4`, `bb8c4068`, updated 2026-12-10) | `EngineStructural` prefixes are saved whenever their coverage budget allows without protecting the same request's deeper turn-closure budget; intra-message shared prefixes without markers are not split; concurrent cold requests admit in parallel from root | `EngineStructural` leading prefixes (system/developer/tools) are admitted on **first sighting** under the ordinary optional-capture budget, while a request's own newly published `EngineStructural` checkpoint handles are excluded from shrinking that same request's later `InputReplay`/turn-closure recovery gain (`excluded_fallbacks`) so multi-turn chains still survive a full cache; on fresh bind with `automatic_checkpoints`, `PrefixStore::match()` mid-edge divergence frontiers (`>= 64` tokens beyond reused frontier, media-boundary aligned) auto-inject a `SharedPrefix` capture and seed one prior demand sighting; during fresh admission, single-flight prefix warming defers followers whose shared prefix (`>= 64` tokens beyond existing reuse, including dynamically injected common prefixes) is already being warmed by an active materializing/prefilling leader without blocking unrelated requests, waking on publish/skip/prefill-exit/pause/cancel | `493b78c4`/`bb8c4068` had fixed multi-turn chain collapse under a full cache by deferring `EngineStructural` admission to the second sighting, which caused two full cold misses before hitting on request #3 (issue #79) and left concurrent cold waves prefilling the same prefix N times; requests sharing long prefixes inside the user message collapsed to the system boundary (issue #78). Same-request fallback exclusion preserves both 1-hit system reuse and full-cache multi-turn survival without needing a second sighting. Also eliminates the coordinator capture/reclaim CPU stall (caching `RecoveryCostEvaluation` across a capture's `ScopedEvaluation`, reusing freshly built `RecoveryLedger` basis, zero-copy `ContextPool::assess_plan`, zero-alloc `probe_restore` / `demotion_for_group` / `drop_redundant_host_replicas`, O(N log N) `released_histories`/`released_pages`). Source integrated across `qwen4_exp`, `qwen3_5`, `inkling2`, and `glm5next` with CPU unit and `EngineCore` tests (`ninfer_prefix_store_test`, `ninfer_resource_manager_test`, `ninfer_qwen4_exp_packed_prefill_test`); RTX PRO 6000 Blackwell `Qwen4-35B-A3B` HTTP probes verified 1-hit structural reuse (99.6% on req #2), multi-turn closure preservation (99.7% on turn 2), intra-message prefix discovery (99.7% on k=3, TTFT 262 ms -> 25.3 ms), and 4-way concurrent single-flight warming for both structural system and unmarked intra-user prefixes (1 cold + 3 hits on wave 1); saturated-cache GPU coordinator latency and real-checkpoint test suite (`conversation_chain_survives_a_full_cache`) remain pending |
| Saturated-cache reclaim, prefill capture decoupling, bounded admission reclaim, and System One attribution/cache hygiene (Wave 1, 2026-12-10) | Single-page demotions can mix Main KV and MTP pools from the same history and run per-shortage without headroom batching; prefill launch runs full synchronous optional-capture reclaim before first token and can split short suffixes; fresh admission runs unbounded synchronous reclaim loops in one cycle; fork-only System One metrics and cache publication | Class-separated demotion planning and donor selection eliminate collateral MTP pool mixing while supporting cross-class cold donors on multi-block deficits; single-step execution demotions expand to bounded 32-page headroom when Host space is free without extra Host evictions; `PageDirectory`/`StateDirectory`/`HistoryDirectory`/`ContextSnapshot`/`ContextPool`/`ResourceManager`/`ReclaimSelection` cut saturated-cache reclaim planning overhead across `qwen4_exp`, `qwen3_5`, `inkling2`, and `glm5next`. Prefill launch uses `CaptureReclaimMode::EssentialOnly` (deferring prompt-end optional captures post-TTFT), suppresses `< 100`-token non-essential mid-suffix splits, and skips `InputReplay`/`Continuation` leaf saves on explicit packed candidate-logprob 1-token scoring branches; fresh admission caps reclaim-requiring admissions to 1 per cycle while resident lanes are active and applies per-cycle wall-clock budgets (12 ms active / 50 ms idle) without busy-spinning. `SystemOneOutcomeAccumulator` merges overlapping concurrent branch wall-clock intervals, tracks per-family roots for warm inter-request hits while separating `intra_request_reused_tokens`, stops unkeyed 1Q text-only calls from publishing, and downgrades unkeyed multi-Q state breakpoints to `RequestedAutomatic` | Source integrated across `qwen4_exp`, `qwen3_5`, `inkling2`, and `glm5next`, runtime, and serve. Verified with a clean zero-`/FORCE` Windows 11 Release build (MSVC 19.51, CUDA 13.3 `sm_120a`, Ninja; `ninfer-serve` and all 11 Wave 1 test binaries linked cleanly, plus standalone MSVC 19.51 compile checks on `qwen3_5`/`inkling2`/`glm5next` `session/reclaim.cpp`) and 11/11 CPU CTests passing with `CUDA_VISIBLE_DEVICES=""` (`ninfer_context_pool_test`, `ninfer_scheduler_test`, `ninfer_engine_schedule_test`, `ninfer_resource_manager_test`, `ninfer_recovery_test`, `ninfer_prefix_store_test`, `ninfer_optional_context_test`, `ninfer_qwen4_exp_packed_prefill_test`, `ninfer_typesafe_schema_test`, `ninfer_rerank_test`, `ninfer_request_log_test`). Windows 11 RTX PRO 6000 Blackwell serving qualification (`Qwen4-35B-A3B` NVFP4, 16 GiB Device + 12 GiB Host FP8 KV, MTP K=5, saturated to `17.02–17.17 / 17.18 GB` Device, `12.64–12.84 / 12.88 GB` Host, `41,340–45,780` occupied KV page groups, `236–258` histories, `191–217` states; baseline `req#1018–1025` had `23,180–31,222` KV groups, `362–514` histories, `277–326` states): saturated cold prefill (`max_tokens=1`, thinking off, 0 concurrent traffic) improved client effective throughput `1.45–2.20x` across `6.8K–260.5K` (`6.8K` `0.401s`/`16.97k` vs `0.767s`/`8.65k`; `28.6K` `1.717s`/`16.66k` vs `3.489s`/`8.20k`; `58.5K` `3.349s`/`17.47k` vs `7.366s`/`7.94k`; `122.8K` `8.337s`/`14.73k` vs `11.752s`/`10.14k` at `119.2K`; `260.5K` `17.282s`/`15.07k` vs `24.654s`/`10.26k` at `253.1K`, with `engine_boundary` `6.830s -> 2.369s`, uninstrumented residual `2.277s -> 0.045s`, `engine_commit_output` `0.394s -> 0.803s`); saturated pure-decode spill (3x `max_tokens=1024`, `finish=length`, `268–291 tok/s`, 0 concurrent traffic) cut 5s `engine_boundary` from `3.22–3.58 s` to `0.075–0.091 s` (`0.99–2.67 ms/spilled page` vs `~294 ms/page`) with `d2h_mtp = 0` across all 120 spilled Main KV pages; saturated 99.8%-cached short-suffix multi-turn (`~15K` prefix + 5 turns adding `+34` new tokens each, with 3 concurrent requests overlapping turns 3–6) cut TTFT to `26–46 ms` (vs `454–594 ms` baseline on `~30K` +29 new tokens), `engine_boundary = 0 ms`, residual `1 ms`, and preserved `99.77%` prefix reuse across all 5 continuation turns; PR #80 regression probes (`#79a` 99.6%/99.7%, `#78` 99.7%, `#79b` 1 cold + 3 hits) all passed with zero errors in engine logs. Pending hardware qualification: GPU real-checkpoint CTest suites (`test_reclaim_real`, `test_engine_real`), RTX 5090, and Linux G4 |
| `qwen4_exp` `B=1` workhorse prefill CUDA graphs, eager launch fusion, and adaptive solo-4096 / concurrent-2048 chunking (Wave 2, 2026-12-10) | `qwen4_exp` prefills run strictly eager (~1,300+ launches/chunk, crossing the Windows WDDM 1,024-kernel submission cliff at ~30–38 ms/chunk host `session_call`); `--prefill-chunk` is fixed regardless of competing decode lanes | Wave 2B fuses three high-frequency prefill kernels (`qsa/indexer` persistent cooperative multi-window indexer, `gated_residual/mix/fp8` `finish_split_k_down_encode_up_kernel`, and `moe/.../h2048_engine` cooperative `group_tiles_coop_h2048`) to drop eager prefill launches below the WDDM 1,024-kernel cliff. Wave 2A adds immutable `PrefillGraphSuite` capturing workhorse `B=1` packed-prefill widths (`{prefill_chunk}` -> 7 graphs at `2048@256K`; `{2048, prefill_chunk}` -> 13 graphs at `4096@256K`) with process/device-guarded representative-bucket warmup (3–5 passes once per device), zero replay launches during capture, and clean eager fallback for short tails, `B>1` packed prefill, vision, prompt readouts, Host PLE, overlays, and `CUDA_GRAPH_DISABLE=1`; `Session` adaptively caps prefill/replay chunks to `min(prefill_chunk, 2048)` while any peer lane is `Phase::Active` and uses full `prefill_chunk` when solo | Source integrated across `qwen4_exp` ops/program/session and tests (`feat/wave2-prefill-launch-and-chunking`, clean zero-`/FORCE` Windows 11 Release build on MSVC 19.51 / CUDA 13.3 `sm_120a`, 6/6 CPU CTests including `ninfer_qwen4_exp_prefill_graph_test` + `py_compile` PASS). Windows 11 RTX PRO 6000 Blackwell hardware qualification (`Qwen4-35B-A3B` turbo NVFP4, 16 GiB Device + 12 GiB Host FP8 KV, MTP K=5, 0 errors/warnings in engine logs): 4/4 GPU op oracle suites PASS (`ninfer_qsa_indexer_test` 111/111, `ninfer_hc_combine_mix_fp8_test`, `ninfer_hc_mix_fp8_test` 170/170, `ninfer_moe_block_scaled_test nvfp4 --geometry 2048` 4/4), plus `ninfer_ple_disk_prepare_gpu_test`, `ninfer_qwen4_exp_shortlist_test`, `ninfer_qwen4_exp_graph_kernels_test`, and `ninfer_qwen4_exp_reclaim_real_test` (38.8 s) all PASS. Same-binary idle-GPU A/B (`CUDA_GRAPH_DISABLE=1` vs graphed `2048`, 4 lengths `539..146,409` tok crossing `K2..K256`): **96/96 tokens bit-exact (`0.00000` max `\|Δlogprob\|`)**; eager Wave 2B cut `session_call` from Wave 1 `30.3–37.5 ms/u` to `7.75–10.40 ms/u`, and graphed Wave 2A cut `146.4K` `session_call` further to `0.73 ms/u` (`565.4 -> 53.2 ms`, 10.6× over eager / 51× over Wave 1; TTFT `6.978 -> 6.808 s`, `21.59k tok/s` GPU); isolated `PrefillGraphSuite` calibration delta `+16.0 MiB` (`2048`, `5.0 s` vs `5.2 s`) and `+36.0 MiB` (`4096`, `5.7 s` vs `5.2 s`). Solo `--prefill-chunk 4096` vs `2048`: `+3.7%` (`7.4K`), `+6.1%` (`30K`), `+7.1%` (`146.4K`, TTFT `6.808 -> 6.356 s`, `23.12k tok/s` GPU); concurrent 512-tok streaming decode + `59.4K` prefill verified adaptive throttling (`16` units solo `~3,957 tok/chunk` -> `30` units concurrent `~2,047 tok/chunk`, overlap decode ITL p50 `97.0 ms` / p95 `102.1 ms` / max `105.7 ms`, solo ITL p50 `6.9 ms`); vision fallback (`102` tok), non-zero lane (`>=3`, `9.2K` at `3.10 ms/u`), `B>1` packed `/v1/rerank`, PR #80 probes, and `set_ple_residency(Device -> Host -> Device)` rebuild (`21K` post-reclaim `2.21 ms/u`) all PASS; byte-identical Wave 1 vs Wave 2 serving A/B matched 168/168 tokens across `539..146,409` tok (and a Wave 1 `4096` control matched Wave 2 `4096` to 5 decimal places, confirming the `turbo` NVFP4 `2048 vs 4096` `FusedDownWide` dynamic `split_k` score difference is pre-existing). `ninfer_qwen4_exp_engine_real_test` passed 19/28 cases (including `graph matches eager`, `host round trip`, `conversation chain survives a full cache`, `prompt hidden states` 0/41.9M diffs, `mtp graphs and ragged batches`, `mtp long fp8`, `long concurrent reuse`, `mtp shared prefix promotion`, `mtp staged materialization ledger`); the 9 failures are pre-existing/artifact-specific (`3` Flash-Next `e512_k10` trace assertions, `2` `B=4/8` decode parity cases outside Wave 2 thresholds, `2` `turbo` FP8 `split_k` chunk/causal-score cases, `1` `mtp host round trip` expecting Wave 1's eliminated collateral MTP spill, `1` `vision generation and reuse` cache mismatch). Pending hardware qualification: physical RTX 5090 (`170 SM`, `96 MiB L2`, `MaxQueries=128`) and Linux G4 |
| `qwen4_exp` Blackwell (`sm_120a`) GPU prefill kernels: QSA union-grouped FP8 sparse GQA + persistent indexer, NVFP4 H2048 MoE, and FP8 HC TMA up + chunked GDN + SM-aware `WaveCtas` (Wave 3, 2026-12-10) | `sparse_gqa_union_grouped` falls back slowly on scattered `U > 960` selections and `qsa_indexer` uses round-robin partitioning; NVFP4 H2048 MoE stages FP32 contributions and 8-warp TMA; HC up-projection uses non-TMA FP8 MMA with 2-tier SM `WaveCtas`; chunked GDN uses unpacked control/recurrence buffers | Wave 3A adds pre-sort positional-diff + 8192-bit bloom guard, full-prefix shortcut, overlaid `<= 99 KiB` in-CTA 8-warp per-query fallback (`U > 960`, **3.2–5.5×** scattered; `+1.3–3.5%` tradeoff at compact `U <= 512`), and tile-compacted split-QK union loop in `sparse_gqa/grouped.cuh`, plus 64-bit contiguous per-CTA job ranges in `indexer_persistent_windows_kernel` (**-6–12%**, beating unfused). Wave 3B cuts NVFP4 H2048 MoE prefill **-27–33% (`1.37–1.49×`)** at 2K/4K via BF16 `contributions_bf16`, 16-warp `Cols=128` TMA, `wide_shared_mma` `ldmatrix_x4`, 3-CTA/SM FP8 Gate, and delayed PDL. Wave 3C adds HC `UpTma64x128` (**-21–25%**), chunked GDN packed `ControlChunk` + block-recursive `(I+L)^-1` + group-shared QK + dual-buffered recurrence (**2.17–2.28×**, **-24.7–27.8%** workspace), and 3-tier SM-aware `WaveCtas` (`82 / 170 / 188` SMs) | Source integrated across `src/ops` + `tests/ops/moe` (`feat/wave3-gpu-prefill-kernels`, 16 files, clean zero-`/FORCE` uniform-STL Release build under CUDA 13.3 `sm_120a`, `git diff --check` clean). Windows 11 RTX PRO 6000 Blackwell hardware qualification: 7/7 combined GPU FP64 oracle suites PASS (`ninfer_qsa_sparse_gqa_test --format fp8` 251/251, `ninfer_qsa_indexer_test` 111/111, `ninfer_moe_block_scaled_test nvfp4 --geometry 2048` 4/4, `ninfer_hc_combine_mix_fp8_test`, `ninfer_hc_mix_fp8_test` 170/170, `ninfer_linear_add_fp8_test`, `ninfer_gated_delta_net_test` 401/401) and `compute-sanitizer` (`memcheck` + `synccheck` + `racecheck`) verified 0 errors / 0 hazards across all three tracks. End-to-end `Qwen4-35B-A3B` turbo NVFP4 serving (`--prefill-chunk 4096`, FP8 KV, MTP K=5, 0 external traffic, 0 errors/warnings in engine logs): GPU prefill hit **`30.80k tok/s`** (`8.1K`, `+14.1%` vs idle W2), **`31.25k tok/s`** (`32K`, `+22.5%`), **`30.15k tok/s`** (`63.3K`), and **`28.24k tok/s`** (`155.9K`, **`5.55 s` TTFT**, `+22.1%` vs idle W2), with `24/24` exact parity on `32K`/`63K`/`156K` (expected BF16/FP8 near-tie diffs on `636` idx 1 and `8.1K` idx 23); concurrent `35.3K` prefill beside streaming decode preserved adaptive `4096 -> 2048` throttling (`10` -> `19` units) with overlap decode ITL `p50 68.0 ms` / `p95 74.2 ms` / `max 76.0 ms` (vs W2 `97.0 / 102.1 / 105.7 ms`); `/v1/rerank` dropped `0.399 -> 0.179 s` (`2.23×`), solo MTP-5 decode reached `292.0 tok/s`, vision fallback (`0.070 s`) and PR #80 probes passed, and graph calibration delta was `+0.19 MiB` (`86.00 -> 86.19 MiB`, load `37.4 s` vs `33.7 s`). Pending hardware qualification: physical 82-SM RTX PRO 4500 SE (`WaveCtas` 82-SM tier), physical 170-SM RTX 5090, and Linux G4 |
| JSON structural whitespace | unbounded at every site | each run is limited to 128 bytes, at the root and inside containers and const/enum literals | Sampling could stay in whitespace until the output limit and never reach the value. On the final source a schema request with a thinking budget of 2 returned 160 tokens of whitespace from the first byte, and `{"const":{"changed":true}}` did the same inside the object once the root alone was bounded, so every site needs the limit. Upstream's test rejects "an arbitrary length limit" but only checks 80 spaces, and it passes unchanged. Cost: the first JSON compile in a process took about 260 ms instead of about 9 ms on the Qwen3.8 vocabulary (about 171 ms at a limit of 80, 77 ms at 32); later new grammars in that fixture took about 10-45 ms. Decode time for the same output is unchanged |
| Static YaRN RoPE (`--yarn-factor`) | the Qwen3.5 position capacity is the artifact's `max_position_embeddings` (262,144) and the converter rejects scaled RoPE | opt-in startup factor in (1,4] for Qwen3.5-family Text RoPE (MTP scaled with it), never stored in the artifact; `max_context` up to `floor(F*262144)`; the causal-attention visible-key envelope rises from 262,144 to 1,048,576; Supervisor limits come from the artifact and the YaRN choice | Community request for 1M-token contexts, documented by Qwen for these checkpoints. Integrated into `workstation` by PR #42 (`f6443b0ef`); the following is feature-specific qualification from that change. Hardware qualification is Linux G4 only: the FP64-oracle RoPE and 1M-key attention suites and Qwen3.8-27B retrieval, speed and memory at 256K, 515K and 1.04M ([performance](../performance.md#yarn-long-context-qwen38-27b)). Native Windows builds the products and tests with MSVC and passes the CPU-only CLI, startup-option, Supervisor and dashboard tests; GPU tests and inference ran only on the G4, so no Windows, Workstation Edition, RTX 5090, OrcaRouter or 35B MoE inference was run. The design was compared with an outside contributor's Flash-Next 1M YaRN experiment (same YaRN parameters, enabled automatically above 262,144 there); no code from it was used. DFlash drafts are not scaled. Fork feature; nothing upstream to port |
| Idle unload (`--idle-unload`) | the model is resident for the life of the process; the fork's Supervisor used to stop the whole process after an idle period, so the port refused connections until a manual start | the server keeps listening; after the idle limit the Engine is destroyed, `/health` answers 200 with `model: unloaded`, and the first model request reloads it with the startup options while concurrent requests wait for that one load (503 `model_unavailable` if it fails). `GET`/`POST /admin/residency` read and change the limit live; the Supervisor's idle choice now sets it | A stopped engine looked down to clients and health-checked routers until someone started it again. Fork feature; nothing upstream to port. Residency state machine covered by `ninfer_model_residency_test`; real-model HTTP contract by the opt-in `ninfer_serve_idle_unload_real_test` |
| `POST /v1/rerank` | no rerank route | Jina-shaped rerank scored by an in-process System One Choice; `GET /v1/models` advertises `ninfer-choice-rerank-v1`; missing or wrong API key is HTTP 401 with the OpenAI error object | Added 2026-10-02. `return_documents` defaults to true. Choice labels stay off the public response |
| HTTP content codings | cpp-httplib built without zlib or zstd: any compressed request body is an empty HTTP 415, and responses are never compressed | `ninfer::httplib` is built with zlib and zstd (vendored static zlib 1.3.1 and zstd 1.5.7 on Windows, the system libraries on Linux): request bodies with one `gzip`, `deflate` or `zstd` coding are decoded (the payload limit applies to the decoded size too), other codings are 415 and undecodable bodies 400 in the route's protocol; JSON and text responses are encoded for clients that accept gzip or zstd, never SSE. The Supervisor proxy drops `Content-Encoding` and `Vary` between hops | TypeSafe's SDKs (Python 0.7.5, JavaScript 0.7.0) zstd-compress every body from 1 KiB, so System One was unusable from them. Added 2026-11-30; covered by `ninfer_http_request_encoding_test` on the wire, `ninfer_http_error_handler_test` and `ninfer_supervisor_test`. Fork feature; nothing upstream to port |
| Resident lane capacity (`54466d120`) | `max_concurrency` without the 8-lane ceiling; Op contracts reach B=64 | `kMaximumConcurrency = 8` stays the startup limit on every entry point; Ops keep their wider contracts, and fork-only fused routes that stop at eight rows (FP8 k2560 GDN) materialize above it | The product contract is one to eight requests (AGENTS); the Supervisor plans and the desktop reserve are sized for it. Added 2026-11-30 |
| GDN control split for `[64,2048]` (Qwen4-35B-A3B; `4366c7b66`) | the number of partial sums follows the launch width: 8 through 1,024 columns, 4 through 2,048, 2 through 4,096, 1 beyond | 8 from 128 columns at every width, a launch beyond the cooperative capacity sliced by columns; one column, 2-16 and 17-127 columns keep upstream's routes | A row's g and beta changed in their last FP32 bits with the prefill chunk width and the model amplified it: with the MoE and sparse-GQA corrections applied, `prefill chunk invariance` still differed at 3,587 of 3,599 scores (up to 4.86 nats) between chunks 1,024 and 4,096 on the RTX PRO 6000 ([record](../performance.md#prefill-chunk-invariance-2026-10-06)). Flash-Next's `[96,2560]` control already keeps one split. Changed 2026-12-05. On the RTX PRO 6000 the `[64,2048]` column case fails upstream's table at 22 comparisons and passes this one, and the Engine case is exact at chunks 2,048, 1,536, 1,024, 768 and 640 against 4,096; at 2,048-token chunks no cost was resolved (+1.16% cold with overlapping ranges, workspace identical). On the RTX 5090 the column case fails and passes the same way and the Engine case is exact at the same five widths; its cost is not measured there. The materialized norm+control table of this geometry (Qwen3.5 family) is unchanged and still follows the width |
| Speculative length policy (`d1e00f8b2`, `df59d316c`) | `adaptive` by default: startup calibration, then shorter verification when drafts are unlikely to pay off | `fixed` by default on every entry point; `--spec-length-policy adaptive` (and `spec_length_policy` in the Supervisor) opts in | The fork's best draft length is per task, and the policy changes which drafts each row verifies; it stays opt-in until measured on the fork's own workloads (the 27B with MTP). Calibration runs at every Engine construction, including each idle reload (357 ms for Inkling-2-Mini on the G4). On Inkling-2-Mini (G4) adaptive verification was within 2.3% of fixed on copy-edit decode at C=1–8 and 17–34% slower on 8K–256K retrieval answers ([performance](../performance.md#upstream-sync-22c225b60-and-inkling-2-mini-on-colab-g4-2026-11-30)). Added 2026-11-30 |
| Readout-bearing prefill (`74d0c8276` and the packed-prefill series) | every text prefill can join a packed ragged batch | a request with token logprobs, prompt-position logprobs, hidden rows or reasoning features prefills exclusively on the sequential route | The packed route publishes no per-position readouts, so System One, TypeSafe, text-form `/v1/score` and hidden rows would fail or read stale state. Added 2026-11-30 |
| Flash-Next multi-request prefill (the packed-prefill series) | several prompts share one packed prefill launch | Flash-Next prefills one request per step; Qwen3.5 and Inkling keep the packed batch | Flash-Next's short-launch routes (A16 MoE, small-T projection tiles, sparse-attention plans) follow the launch's token count, so a packed prompt's first token depended on which requests arrived with it: `batched matches single` diverged at B=4 and B=8 away from ties, while the same requests prefilled one at a time match exactly. The expert route trace also published positions past a row's end on the packed route. Added 2026-12-02 |
| Sparse-GQA plans (`676e119c2`, `d01e04bac`, `51e30a8c3`) | partitions, tile rows and softmax schedule follow a cost model over the total query count | windows of up to 48 queries take the one-query plan; launches of 256 queries or more take the plan of a launch too wide to split; the cost model decides only in between; for 16Q/2KV the cost model plans for the L2 regime at every bucket, so no plan above K2 depends on the bucket | FP16 probabilities depend on each partition's maximum, so the cost model made a decode column differ bitwise alone and inside a verification batch, and a prompt's scores differ with its prefill chunking (3,365 of 3,599 scores, up to 7.51 nats, between 4,096- and 1,024-token chunks). The exact column check fails at 512 and 2,053 tokens without the first rule, the exact `prefill_windows` check without the second. Short windows restored 2026-11-30 (first restored in the October sync); wide launches 2026-12-02. Qwen4Exp sequence frames pass the bucket of `max_context`, so the cost model's L2-residency test followed the configured limit instead of the cache: the scores of the same 151-156-token rerank requests changed between 65,536 and 131,072 with K8V4 and between 32,768 and 65,536 with FP8 on both the RTX 5090 and the RTX PRO 6000 (the winner changed with K8V4 on both and with FP8 on the RTX 5090) and were bit-identical where the plan did not change, while both plans stayed inside the A16 criterion against FP64 on the captured operands (largest relative L2 0.00167 of 0.0028 over ten layers and both formats). Capacity rule added 2026-12-05: plan equality across K8..M1 is checked on the host. On the RTX PRO 6000 the sparse-GQA suites pass (1,169 of 1,169 cases) and six of six rerank cells are bit-equal across 32,768, 65,536 and 131,072, so FP8 scores at 65,536 and 131,072 differ from those of the previous release; a cold 125,398-token prefill at a 131,072-token context, compared against that release with each KV format, resolved no difference at three runs per arm (worst candidate run +211 ms, K8V4). On the RTX 5090 the K8V4, NVFP4 and FP8 sparse-GQA suites pass (223, 214 and 247 cases). The K8V4 four-document rerank preserves every score across forward, repeated and reversed requests at 65,536 and 131,072, correcting the previous 128K winner. The BF16 and INT8 suites, FP8 rerank and timing are unmeasured on this device. Prefill throughput over histories that leave L2 is not separately measured |
| Grouped integer conversion (`2519b6fdc`) | `grouped_mse` only | `grouped_mse` by default; `grouped_absmax` registered and pinned by the `nvfp4full` and OrcaRouter recipes | Re-conversion reproduces the published fork artifacts, and `verify_nvfp4full.py` stays bit-exact. Moving those recipes needs a KL gate of absmax against mse. Added 2026-11-30 |
| Block-scaled MoE compute kernel (`a107b983a`) | shared compute kernel edited for the Spark dispatch | the fork's kernel generation (with expert subsets and token validity) is kept | The shared edits target a different kernel generation; Spark is not a fork target. Added 2026-11-30 |

## Dropped

Approved by Igor, 2026-09-27 and 2026-09-28.

| Item | Reason |
|---|---|
| `84f0347f` tool-call recovery, POST `/admin/vram` | Lost in the 2026-08-30 merge; superseded by upstream's parser and `f704502a` |
| `3c6e41ec` merge integration fixes | Specific to the 2026-08-30 merge |
| `98fa9c14` explicit pimpl move operators | Targets the removed qwen3_6 template API |
| `a7c24564` `362aa76c` `7de1c559` KV-store lift | v3 owns the logical/host KV stores under `models/qwen3_5/program/storage` |
| `48c11931` Flash-Next MTP brief | Completed plan |
| `NINFER_BUILD_MEDIA=OFF` stubs | v3 makes FFmpeg and libcurl mandatory |
| `supervisor-logs-demo/`, `bench/d20_results*/` | Measurement output, not source |
| Private-catalog clamp from `aec32ee0` | Removed capacity that exists: v3 backs catalog entries with idle lanes' state slots as well. By its own account it only corrected a reported number |
| An external evaluation handoff plan | Completed 2026-09-07 handoff plan |
| `db1a3694` device-gated W4A4 raster | Not reproduced on v3 (above) |

`tools/freq_corpus/fixtures/ranking/*.i64` are upstream's own files (the default ranking of the
27B proposal head) and stay.

## Flash-Next v3

**Source integrated October 4, 2026; migrated to upstream runtime October 8.**
The results below predate the runtime sync unless explicitly stated; see its qualification above.
The `workstation` working tree carries the text port from
`m3/4-text@577a1bcd` over its `6ad46d87` base, with native MTP and Vision added on the current
workstation Engine contract. The original architecture source remains the pre-v3
`research/qwen4-flash-next` line. No generic model base class or alternate inference route was
introduced.

The package now includes text prefill/decode, QSA/GDN/PLE continuation state, causal scoring and
hidden-row readout, CUDA Graphs, prefix reuse, constrained output, recursive MTP drafting with
accepted-prefix replay, and the shared Vision encoder through explicit Vision parameters.
MTP keeps its own QSA forming-block state and KV frontier; verification snapshots are disjoint
from resident checkpoints. Vision BF16 projection shapes include the 4304-wide partial-K tail.
A disjoint MoE workspace fixes operand overlap in the recovered text port. Keeping the wide
hyper-connection up projection in FP32 fixes a scoring/readout discrepancy. Batched GDN
projection/convolution retains FP32 and the single-row accumulation order to prevent an
away-from-tie trajectory divergence.

Qualification uses a Colab G4 RTX PRO 6000 Blackwell Server Edition, CUDA 13.3 and GCC 13.3.
Focused checks pass for text graph/eager parity, strict B=2/4/8 comparison (remaining differences
at exact ties), scoring/readout, MTP K=1/3/5 graph replay and eight heterogeneous requests,
ragged budgets, context limits, FP8 KV across QSA selection, seeded sampling with penalties,
constrained JSON, image reuse and ordered video frames. Host pressure demonstrably transfers
both recurrent state and KV, including MTP KV; resumed tokens exactly match device-only resume.
Changed math passes independent FP64/codec oracles at the affected production shapes.

End-to-end v2 parity is **not accepted**: the 27-request BF16 comparison has 8 identical
trajectories, a 9.625-nat first-divergence gap on one tool prompt, and mean/maximum absolute prompt
logprob differences of 0.948762/16.452988 nats. The shared-prefix top-20 proxy meets its mean/p99 bounds;
the greedy-gap and prompt-logprob criteria fail. Causal-prefix independence passes exactly.

Numerical acceptance moved to an independent transformers oracle. That gate fails one of five
metrics, mean chosen-token difference, entirely on one long document.

A pre-registered 27-document long-context follow-up finds no v3 regression against v2. The
maintainer accepted v3 numerically on October 6, 2026, with the gate's failure kept on record.

The same study found v3 was not prefill-chunk invariant, while v2 was. The cause was M-dependent
split-K in the GDN control projection and final-wave split-K in the FP8 projections.

Both are now removed. Prompt readouts and generated tokens are bit-identical across chunk sizes,
except inside a final chunk shorter than 256 tokens, as with v2. The real-artifact Engine case
`prefill chunk invariance` checks this.

The [active plan](../research/flash-next-v3-port-2026-09-29.md) records the criteria, results and
attribution.

The strengthened MTP target comparison initially failed beyond its 0.05-nat tie bound.
Corrections preserve ordinary decode projection arithmetic across speculative widths and fix
QSA's batch-dependent FP16 probability partitioning. The K=1/3/5 eight-prompt comparison now
matches all 96 generated tokens per request. All 16 focused Engine cases pass after correcting
case-sensitive image/video assertions; current ordinary/MTP timings include the correction costs.
With the chunk-invariance case added, all 17 pass on the G4 as of October 6.

MSVC 19.51 and CUDA 13.3 compile and link the native Windows Engine test, CLI, server and Supervisor. Build outputs
were redirected after the original build volume exhausted disk space; the link reports a CRT
library conflict warning.

Windows GPU runtime qualification (October 6-7, 2026) ran on an RTX PRO 6000 Blackwell
Workstation Edition beside the desktop: the 14 Flash-Next Op tests, the qwen4_exp loading test
and all 17 real-artifact Engine cases pass, and `ninfer_bench` matches the G4. The serving
configuration the G4 used (context 131072, KV capacity 262144, concurrency 8) does not fit beside
the desktop: startup correctly refuses a 9.8 GB runtime reservation with 7.5 GB available.

Windows serving on this runtime (October 11, 2026, release build `27cd69b2`, LGPL FFmpeg) uses
context 131072, KV capacity 262144, concurrency 4, prefill chunk 8192, FP8 KV, Vision and a 6 GiB
desktop reserve; startup leaves 10.9 GB free without speculation and 8.7 GB with MTP K=3. An
HTTP API suite of about 120 checks across Chat Completions, Responses, Anthropic Messages, score,
rerank, System One, Vision, tools, structured output, logprobs, caching, concurrency, cancellation
and needles at 31K and 107K tokens passes on both, except the multi-turn reuse check described
under open questions and a greedy empty answer under `tool_choice:"none"` (model behaviour). Greedy
outputs are byte-identical with and without MTP; speeds are in
[performance](../performance.md#windows-serving-mtp-draft-count-2026-10-11). The artifact's official
template rejects developer and later system messages, so serving uses `--chat-template` with the
maintained `qwen3_8.jinja`.

Native Windows GPU tests at `27cd69b2`: 156 of 159 CTest entries pass without artifacts. The two
JSON Schema and tool-schema Python oracles time out in their `--probe` subprocess, as they do with
binaries built at `2f08a0b2`. `hyper_connection` failed once with a host `bad allocation` while
host RAM was nearly exhausted and passes on rerun. With the Flash-Next artifact, 17 of 21 Engine
cases pass in the full run. The other four failed in `cudaMallocHost`: the first reported out of
memory, the next three `cudaErrorAlreadyMapped`. In fresh processes `mtp long concurrent reuse`,
`mtp shared prefix promotion` and `mtp staged materialization ledger` pass alone, while
`long concurrent reuse` (no speculation) fails again with `cudaErrorAlreadyMapped`. That case passes
on the Linux G4 at this revision; its Windows cause is open. The Qwen3.8-27B real-artifact tests were
not run on Windows at this revision.

Three fatal engine failures found on October 6 are fixed
([causes and evidence](../research/flash-next-v3-port-2026-09-29.md#fatal-engine-failures-found-2026-10-06-fixed-2026-10-07)):
- `selected pressure target could not be sealed`: a burst of admissions planned while an earlier
  admission's StateImage Fork was unsettled. It also affected the 27B; the October 8 runtime replaces that planner;
- `candidate token ledger does not match prompt length`: the Flash-Next MTP round borrowed a staged
  materialization's prompt ledger as scratch;
- `KV committed frontier is invalid`: after a capture, a Flash-Next request with MTP re-mapped only
  its Text KV.

Current and earlier G4 performance/resource results and their costs are in
[performance](../performance.md#flash-next-v3-on-colab-g4-2026-10-04); the
[active plan](../research/flash-next-v3-port-2026-09-29.md) distinguishes this implementation
from the wider historical M3 qualification criteria. The Supervisor accepts K=1..5 and rejects an optimized draft head for Flash-Next; its native
CPU test passes. This source integration is on `workstation`.

DFlash/DFlash2, v2-only draft-head shortlists and alternate GDN-state/attention modes are not
part of this architecture's v3 contract. MTP uses the full stored output head; BF16 and FP8
row-256 KV are the supported cache representations.

## Deferred

- **Upstream AGENTS numerical policy (`5aaa64869`, sync `22c225b60`).** It accepts cross-path
  differences and speculative on/off token differences that the fork's exact invariance checks
  reject. The maintainer accepted the speculative on/off part on December 2, 2026, on the
  Flash-Next MTP evidence recorded under the sync: speculation is held to batch invariance
  against itself, not to token identity with ordinary decode. The cross-path part stays deferred:
  QSA decode columns, graph/eager parity, prefill chunking and ordinary batching remain exact.
- **Shared block-scaled MoE compute edits (`a107b983a`, sync `22c225b60`).** They target
  upstream's kernel generation; reconsider only if the fork moves to it.
- **Matched Flash-Next versus Qwen3.8-27B prefill study.** Resume with M3: same workstation,
  matched application texts and supported contexts, verified cold and 90%-cached ratios, TTFT,
  uncached prefill and complete request latency reported separately.

## Open qualification questions

- Sync `22c225b60` is not qualified on the RTX 5090 (a native Windows kit for that machine exists
  outside the repository and has not been run), for Inkling-2-Mini on native Windows, for the
  RTX 5090-tuned 27B route changes on the 5090 itself (`dc2a56fb6`, `bc72f8533`, the GDN tiles),
  for Flash-Next decode after the restored short-window QSA plan, for DFlash2 and DFlash
  acceptance after ReplaySSM and unified D128 KV (`65148de2a`, `35c28b500`), or for the 35B MoE.
- `ninfer_qwen3_5_grammar_real_test` fails ("JSON generation was truncated") on the published
  Qwen3.8-27B NVFP4 artifact on the G4, identically on the fork baseline `7be9f613a` and on the
  sync, so it predates the sync. Not yet diagnosed.

- Before the October 8 runtime sync, `prefix_real`'s Host-restore check failed on the
  Qwen3.8-27B NVFP4 artifact identically on the
  pristine base and the fork line (the demoted turn closure is not the selected source): upstream
  behaviour on that revision. The complete suite passes after adopting upstream context
  replacement and preemption; the earlier failure is retained here as historical evidence.
- On the pre-v3 line, exploratory T=1500 GDN input and LinearAdd 5120x6144 NVFP4 fixtures disagreed
  with their oracles on both baseline and candidate; not re-examined on v3.
- `dflash2_real`'s default probe (K=15, one 24-token generation) accepted 21 of 23 drafted tokens
  before the upstream `e31bc99b` merge and 20 of 31 after it; the test passes both times. The merge
  changed the Q8, BF16 and GDN kernels the drafter and target run. DFlash2 acceptance on real
  requests was not re-measured; the production configuration uses MTP, whose acceptance is unchanged. After the
  `d44ab584` merge the same probe accepted 21 of 23 on a Colab G4 (Linux); the Windows figures
  are from the workstation, so the two are not a like-for-like pair.

## Historical qualification of the fork line

Windows, MSVC 19.51, CUDA 13.3, `sm_120a`, RTX PRO 6000 Blackwell (driver 616.92):

- Full CTest at `51474054`: 137 tests, 128 passed, 9 skipped (artifact- or source-gated), 0 failed.
  The pristine base `173948fb` had 127 tests, 120 passed, 7 skipped. Later changes ran their
  focused tests (serve options and schemas for `3cb5e718`, the device sync tests for `300ddb9f`).
- Every changed Op passes its independent oracle test: `candidate_logprobs`, BF16 `[248320,5120]`
  Linear, BF16 LinearTopK, and the NVFP4 Linear/LinearAdd/LinearSwiGLU tests on both rasters.
- Real-model tests on the v3 copies of the production Qwen3.8-27B NVFP4+DFlash2 artifact and the
  re-converted OrcaRouter artifact: loading with MTP and DFlash2, causal scoring, reasoning features
  and Vision workspace pass on both; `dflash2_real` (K=15 and K=7, 8 rows) and every `prefix_real`
  scenario except Host restore pass on the production copy.
- Serving smoke (production flags, MTP and DFlash2): chat with and without thinking,
  image input, reuse across turns, logprobs, `/v1/score`, `/v1/systemone`, required tool calls,
  structured output, Anthropic Messages.
- Production-flag A/B against the pre-v3 build: the fork line matches it within the
  round-to-round drift on a 7,680-token prefill and a 256-token MTP5 decode
  ([table](../performance/rtx-pro-6000.md#v3-port-against-the-previous-release-build-2026-09-28)).
- A 48-entry private catalog is accepted and reported; retention follows the state-image backing
  (`--device-state-slots` and `--host-state-slots`), and evictions are counted in `/admin/stats`.
- Release candidate `2026.09.28-v3port.1` (source `e92c2078`, LGPL FFmpeg; its runtime DLLs are
  byte-identical to those of `2026.09.24-alpha.1`, so only the four executables change).
  - Staged smoke: the release payload ran with nothing but its own DLLs on `PATH`, with
    production flags. It passed 11 of 11 checks: models list, chat with and without thinking, image,
    tool call, `json_object`, `json_schema`, `/v1/systemone`, `/admin/vram`, `/admin/stats` and
    `/health`.
  - Supervisor: on a v3 configuration, the new supervisor lists the four
    27B entries as available and Flash-Next as unavailable (it is still v2).
  - Rendered prompts are byte-identical to the pre-v3 build for 21 request shapes, read back through
    prompt-position logprobs. The shapes cover the default, every effort, thinking on and off, a
    system message, tools, a tool loop, multi-turn with reasoning, preserve, image and `json_object`.
  - Unsupported efforts (`minimal`, `high`, `max`) get HTTP 400 from both builds, but the error
    body differs. The fork line returns `invalid_prompt` on `messages`, with the template's message
    and a Jinja trace. The pre-v3 build returns `reasoning_effort_not_supported` on `reasoning_effort`.
    The fork line restored the pre-v3 contract afterwards (divergence table above).
  - A 24-question `/v1/systemone` replay (`noul`, `choice` and `score` on six states) is
    bit-identical to the pre-v3 build.
  - The upgrade tool, run from a Windows checkout (`core.autocrlf=true`), embeds the chat template
    with CRLF line endings. The vendored Jinja lexer normalizes line endings, so the rendered
    prompts are unchanged; only the embedded bytes differ from a Linux run.

### Final frozen source batch: 1fcc6dc5 through a754fcf3

Integration is in progress on the isolated release branch; it has not been accepted on
`workstation`, qualified on final-source hardware, or published as a stable release.
The batch adopts shared frontend infrastructure with explicit Qwen policy, bounded
execution messages, pure sampling followed by explicit committed-count updates,
separate planning/allocation budgets, configurable memory headroom, bounded Vision
windows, admission before streaming headers, terminal publication after cleanup,
request/retained Context observations, monitor events and recovery-aware fairness.

The fork retains 8 GiB desktop reserve and a 1 GiB default planning headroom.
`engine.memory_headroom` / `--memory-headroom` replaces the intermediate context-slack
setting, without an alias; zero is allowed. Headroom applies during planning for both
automatic and explicit Context capacities, but startup allocation may consume it.
The final complete instance must fit the desktop-adjusted budget. Complete-context
concurrency clamping remains optional and uses native record working sets.

Upstream now supplies resident text graphs with replaceable QSA children and explicit
head activation; those replace the fork's interim resident split without introducing
Host expert offload for models that fit. Both Device-PLE and Host-PLE resident routes
retain independent acceptance. Packed MTP operand binding, logprob/reference/hidden
readouts, prompt-aware repetition penalties, routed-expert traces, nonblocking telemetry,
quiescence, Windows I/O/dependencies and the Supervisor remain fork requirements.
The previously qualified RTX NVFP4 vector/down and shared-term fusion stay selected;
upstream's wider Spark expert-geometry generalization is deferred.

The native graph port includes Core external-event waits and separate captured PLE
handoffs with Host submission bookkeeping. Resident Host-PLE execution replays the
complete graph; bounded expert offload retains its prefix/suffix handoffs. Eager
execution projects the requested head at Text completion, while graph execution
owns its optional head section. Readouts and routed-expert traces follow these
same completed execution boundaries; final-source runtime acceptance remains pending.

Service observation instance IDs and perplexity report timestamps use the fork's
shared platform helpers on both platforms. QSA oracle fixtures follow the selected nested KV preparation parameters
and explicit head geometry, with direct standard-library includes rather than
transitive dependencies. These source/build repairs retain the independent oracle
and fixed numerical tolerances; numerical execution is recorded separately.
The native Context-capacity query also accepts the single-rank resident profile:
its State/KV record geometry is independent of expert placement. The upstream
partition-only query guard otherwise prevents the fork's real Engine fixtures
from selecting explicit complete-context budgets before startup.
The query takes the selected PLE table geometry explicitly, so its Host preparation
reservation uses the actual artifact's row segmentation instead of an empty table.

Focused qualification of this batch uses CUDA 13.3 on RTX PRO 6000 Blackwell.
Linux passes the 19 selected independent GPU Op/graph suites, without skips or
relaxed tolerances, plus eight foundation and 15 product/frontend/configuration
checks. Native Windows (MSVC 19.51, driver 621.14) passes 22 selected CPU contracts
and five GPU suites covering producer-event replay, sampling, exact KV append,
speculative licensing and distinct-input LinearPair. Dense MTP history passes in
eager and Graph modes on both platforms. On Windows the real Flash-Next resident
fixture passes ordinary Graph/eager token equality across eight prompts and MTP
K=1/3/5 Graph/eager/ragged batches. These results do not qualify physical RTX 5090,
all Flash Engine cases, final-package lifecycle, or final performance acceptance.
Those Windows Flash results precede the envelope repair below and must be repeated
for its final source.
The earlier proposal-count and adverse performance findings remain open pending
the comparable final-source measurement and its recorded disposition.

Sequence prefill/scoring retains the fork's fixed logical-context QSA envelope.
The incoming per-chunk visible frontier selected different attention arithmetic
for the same prefix at different chunk sizes. Decode still selects the native
context tier; valid positions and causal visibility remain device metadata.
Eager Main and MTP calls share that tier selector with both graph implementations,
without allocating a tier vector on each eager call.
Final-source chunk-invariance qualification is separate from the Op oracle checks.
The per-chunk frontier failed 3,580 of 3,599 score comparisons against the 4096
control (maximum absolute log-probability difference 8.8285). Restoring the sequence
envelope passes that exact check, but its next Graph/eager check exposed differing
decode trajectories before the eager tier selection was restored.

The first run of the complete Flash-Next Engine set on that source also failed ordinary
batching and MTP target parity (top-2 gaps of 0.125 and 1.0 against a 0.05 near-tie
limit). Forcing one context tier, eager execution, or both left the failures unchanged, so
tier selection is not the cause. A per-layer B=1 against B=2 capture found every value
identical through the MoE input, then single BF16 differences at the MoE output. The
fused T=1 down kernel accumulates in even/odd pairs. `vector_down` matches that order only
in its `NINFER_TARGET_RTX5090` branch, and `compute.cuh` tested that macro without
including `core/platform.h`, so RTX builds silently compiled the other branch. The header
now includes it, and `ninfer_moe_block_scaled_test` checks that a token's public output is
byte-identical from one token through the 48-column vector limit. That check fails at
every width from 2 to 48 without the include and passes with it; both batch cases then
passed three consecutive runs. The earlier Flash Vision failure was a fixture read of a
rate-limited snapshot taken before any sample, not a retained window: the fixture now
publishes a sample first, as the 35B and DFlash fixtures do, with its criteria unchanged.

On the Linux G4 all 26 Flash-Next Engine cases pass on this source. Native Windows passes
the block-scaled MoE suite and prefill chunk invariance on this source; its Graph/eager,
batching, MTP and Vision cases did not complete because the shared desktop GPU lacked the
free memory the resident fixture needs, so they remain unqualified there. The earlier
Windows Flash results predate these repairs.

The asynchronous coordinator kept one thread at a full core whenever a dense request was
active, undoing the fork's blocking synchronization default on a shared desktop. A
deliberate fork divergence now makes it block on the active stream after a poll without
progress. Host experts and Host PLE keep polling, so Flash-Next is unchanged. All 26 Flash
Engine cases and dense MTP history pass with it, as do dense preemption, fairness,
quiescence, scoring, tools and reasoning features. Costs and the unchanged Flash CPU
are in [performance](../performance.md#coordinator-wait-repair-2026-11-06).

Prefix, preemption, quiescence and reasoning-feature fixtures did not compile on this
source (fields moved under `stats`, a removed prompt constant, missing link libraries) and
were repaired without changing their criteria. Two dense failures then appeared. They
reproduce with the coordinator wait removed, so neither comes from it.
`ninfer_qwen3_5_prefix_real_test` stopped at a late system instruction: the next turn
reused 0 of the required 30 tokens and recomputed all 95, so output stayed correct but no
checkpoint existed to reuse. The first `CheckpointStore::reserve` was 117 metadata bytes
short, on an empty catalog. `PageDirectory::coverage_metadata_bytes` planned `2h + 2`
partial-coverage entries, but coverage grows in whole slabs: 256 histories need 514 entries
and allocate 768, which is 61,360 bytes more per pool than planned. Other slack hid most of
that, so it surfaced only on a one-pool engine at minimum capacity, whose budget grows by
2,600 bytes per block against 42,288 with MTP. The plan now counts `2h + 256` entries, which
keeps the marginal per-state cost unchanged. A complete-admission regression in
`ninfer_context_store_test` fails without the change. The prefix fixture's
`cudaEventQuery` interposer has no Windows implementation.

The fixture's Host-restore case then found no pressure. Its 512-token context used 9 of the
36 pages in a KV block, and the pool's five blocks (three State, one per KV pool) held the
retained checkpoint beside the active request, so nothing was demoted and the case could
not reach Host restore. It now sizes its context from the pool geometry, so a retained
checkpoint fills a KV block and a second copy cannot fit. Its assertions are unchanged, and
Device-to-Host demotion followed by Checkpoint restore passes. All fourteen scenarios and
the complete sequence pass on the G4.

As a control, unmodified `a754fcf3` built on the same G4 with the same artifact fails
`explicit-anchor`, `late-instructions` and Host-restore with these exact messages. Its
grammar fixture fails at `thinking control broke constrained content`, the literal thinking
case the `reasoning_prefix` change below makes pass. Neither defect comes from this
adaptation, and both fixes are worth offering upstream. The first-sighting gate is not
involved: disabling it leaves Host-restore unchanged.

`ninfer_qwen3_5_grammar_real_test` stopped at a choice constraint with a thinking budget of
2: content began with a second `</think>`. Upstream `1407c62f` rebuilt `reasoning_prefix`
so its body could end at any partial delimiter match. `\n</think>\n\n` ends with its own
first byte, so a second close could start on the first close's final newline, and the
grammar stayed in thinking after the injected close while the output session had moved to
content. The prefix is now a deterministic first-match automaton, still compiled as an FSM.
`a754fcf3` has the same code; this is worth offering upstream. A byte-level regression in
`ninfer_grammar_test` fails without the change.

The fixture then reached JSON whitespace running to the output limit, an open question on
this line since the pre-v3 build. The fix is a bound on every whitespace run: bounding the
root alone, as previously proposed, left the same failure inside objects. See
[deliberate divergences](#deliberate-divergences-from-upstream). With both fixes the
fixture passes unchanged with no speculation (graphs and eager) and with MTP on the G4, as
does `ninfer_qwen3_5_tools_real_test`. MTP passed before the bound only because it sampled
a different path.

With these repairs the final source passes on the G4: all 26 Flash-Next Engine cases, dense
MTP history in graph and eager modes, every dense real fixture, `loading_real` with and
without MTP, and the selected context, grammar, JSON, tool-constraint and MoE CPU suites.
MSVC compiles the repaired sources and passes the grammar, regex, JSON and tool-constraint
suites. Windows Flash parity on this source and physical RTX 5090 remain unqualified, and
[paired acceptance](../performance.md#comparison-after-the-dense-repairs-2026-11-06) still
fails on the same criteria as before these repairs. The
[disposition](../performance.md#disposition-of-the-remaining-items-2026-11-06) attributes all
three failures: a Flash counter definition, a one-step BF16 tie in the dense drafter, and an
ordinary Flash decode cost from upstream's single resident graph plus a graph dispatch mode
whose trigger is unknown.

The unified FP8 KV codec changes stored cache arithmetic to E4M3FN groups of 128 with
UE8M0 scales. This is a numerical change requiring final-source oracle and real-model
qualification; earlier FP8 results do not qualify it. Existing oracle tolerances are
not relaxed. Existing independent fork test runners remain; the consolidated upstream
Op-test hierarchy and its unsupported-target fixtures are still deferred. Active
fixtures are adapted to current inputs and explicit commit semantics.

GLM5Next is not registered, constructed, converted by the product CLI, or included in
the active model/test source lists. Spark and multi-GPU product activation remain
deferred. Their upstream source history is retained; dormant implementation source
does not advertise support. The separate upstream web dashboard is not the workstation
control surface; the native Supervisor remains the supported application. The fork's
detailed representation and operational references remain active instead of adopting
the upstream documentation consolidation wholesale.

The new frontend/tokenizer ownership follows resource-described normalization and BPE
rules; the OrcaRouter/Qwen2 letters-only single-digit split remains supported explicitly.
Reference-distribution scoring retains its command and readouts while joining the same
startup configuration route as ordinary perplexity. Benchmark collection now uses
upstream request-ID correlation and measurement windows, retaining selected proposal
heads and per-request responses. Method changes must be recorded in comparisons;
earlier adverse exact-MTP-count, timing, load and RSS findings remain unresolved.


The final numerical review found that retaining the old dense-cache fixtures would
leave FP8 encoded with obsolete FP16 row scales. That invalidates their use as
oracles for the new codec. The deferral is therefore narrowed for this affected
boundary: causal-cache and full/prefix-append fixtures now use the upstream scalar
UE8M0 references, packed-record helpers and common OpSuite runner. The prior fixed
attention criteria remain identical. The fork batched full-append entry runs against
that exact scalar encoder, with ragged/Graph replay, untouched bytes and metadata
checks, plus its rejected shape boundaries. Other independent fork runners remain.
The old duplicate append fixture is removed. This is source migration, not a GPU
pass; all these tests still require compilation and execution on final source.

### Fork Qwen4-35B-A3B proposal head

The fork extends Qwen4Exp MTP on single-GPU artifacts with a shared 2048-wide BF16 head.
The optimized route gathers a per-request set of proposal rows and retains full-vocabulary
target verification. Artifacts with their own optimized head keep their declared weights.
The gather, confidence and checkpoint-release checks ran on Windows with a 96 GB RTX PRO
6000 and the 35B-A3B NVFP4 artifact. RTX 5090 and Linux qualification remains open for this
addition. [Measurements](../performance/rtx-pro-6000.md#qwen4-35b-a3b-runtime-mtp-shortlist).

### Fork Qwen4 prompt hidden states

`POST /v1/hidden_states` now reads the Qwen4Exp package. A residual layer returns every
hyper-connection stream of the Main residual (streams x hidden values per token); `-2` is the
stream before block 0 and `-1` the mixed row the output head reads, which has its own width and
is requested alone. A capturing request prefills alone on the sequential route and neither
reuses nor publishes a prefix. [Serving](../serving.md#prompt-hidden-states-post-v1hidden_states)
holds the contract and
[Qwen4Exp execution](qwen4_exp-execution.md) the ownership.

Source integration: the host Session test covers window accumulation and the refused shapes;
two real-artifact cases cover text and image prompts. The causal hidden-readout case no longer
assumes the Flash-Next hidden size, so it also runs on Qwen4-35B-A3B.

Hardware qualification, Linux, 96 GB RTX PRO 6000 Blackwell Server Edition, Qwen4-35B-A3B
NVFP4 artifact:

- Real-artifact cases: one 1,280-token window and two 640-token windows return identical
  words at `-2`, three blocks and `-1`; the `-1` rows equal the causal-scoring hidden rows
  exactly. Ten neighbouring cases (chunk invariance, causal scoring and prefix independence,
  logprobs, graph, batch, Vision, MTP, host round trip) pass.
- Served, 39 checks on prompts of 40, 1,870 and 5,882 tokens and two image prompts: frame
  geometry, payload order, bit-identical repeats, the four refusals, bit-identical captures
  after a cached conversation and beside two chat requests, and an ordinary request still
  reusing its own prefix after a capture.
- Independent oracle: the BF16 checkpoint in Transformers (`Qwen4MoeForCausalLM` at commit
  `08641c5b43af`), forward hooks on the embedding and every decoder layer, the frame's own
  token ids. `-2` is bit-identical. Every tapped block matches its own reference layer better
  than any other, stream by stream. Mean cosine falls with depth: 0.9992 after block 0, 0.995
  after block 10, 0.963 to 0.981 after block 20, 0.915 to 0.960 after block 39, and 0.856 to
  0.944 at `-1` (relative L2 0.04 to 0.35, and 0.31 to 0.47 at `-1`). Through the reference
  head the two `-1` states choose the same token at 72.5 to 78.0 % of positions. A BF16 KV
  cache moves the two long prompts by at most 0.3 points. Both sides predict the prompt's own next token equally often
  (30.2 % reference, 30.8 % engine on the longest prompt). The taps are exact copies of the
  activations the engine computes, so this is the distance between the NVFP4 artifact's
  execution and a BF16-arithmetic reference, and it applies to generation as well; which
  operand accounts for it was not separated. Image positions were not compared: the reference
  run loads no vision tower.
- Cost: eight residual layers of the 5,882-token prompt (771 MB) took 1.6 to 1.9 s of prefill
  against 0.25 s for `-1` alone; of the 1,870-token prompt, 0.29 to 0.48 s against 0.07 s.

The Qwen3.8-Flash-Next mixed artifact ran the real-artifact cases on the same device: both
hidden-state cases (2,560 wide at `-1`, 10,240 per residual layer; identical words across the
two window layouts, `-1` equal to the causal-scoring rows), causal hidden readout, chunk
invariance, causal scoring and Vision reuse pass. It was neither served nor compared with a
reference checkpoint.

Open: a Windows GPU run, RTX 5090, the reference comparison at image positions, and a
reference comparison for Flash-Next.

### Upstream port: Qwen4Exp Host-RAM PLE placement (`a9cebd3b3`, `5e1838029`)

Ported upstream's Host-RAM PLE table placement and SIMD NF4 row decode onto `qwen4_exp` with
native Windows MSVC and Linux support:

- Added `PlePlacement::Host`, C API `NINFER_PLE_HOST = 3`, CLI `--ple-placement auto|device|host|disk`
  and TOML `engine.ple_placement`, plus resolved PLE placement reporting in `LoadSummary` and
  startup logs.
- Implemented `ple::host::Table` (2 MiB aligned backing via `_aligned_malloc`/`_aligned_free` on
  Windows and `posix_memalign`/`madvise(MADV_HUGEPAGE)` on POSIX, supporting both `NF4_G16_E4M3FN`
  and `U4Z8_G16_FP16` shards at widths 128 and 160 with upfront scale validation) and the 8-worker
  `ple::host::RowDecoder` integrated into `ple::disk::PrepareService`.
- Added runtime-dispatched AVX-512 BW/VL and AVX2 `decode_nf4_row_validated` on both MSVC x64 and
  GCC/Clang x86-64 (retaining ARM NEON and scalar fallback).
- `PlePlacement::Auto` now orders candidates `ResidentDevicePle -> ResidentHostPle -> Resident`
  (and `HostExpertsHostPle -> HostExperts` when CPU expert offload is supported), enforcing an
  8 GiB Host RAM reserve (`kHostReserveBytes`) before admitting Host PLE so shared desktops do not
  swap. DFlash2 and lookup drafts continue to require Resident Device PLE.

Source integration & Windows verification (Windows 11, MSVC 19.51, CUDA 13.3, RTX PRO 6000
Blackwell):

- CPU unit tests pass: `ninfer_nf4_test`, `ninfer_nf4_exact` (184,912 entries),
  `ninfer_ple_disk_table_test`, `ninfer_ple_disk_prepare_host_test` (both `nf4` and `u4` across
  single/split fixtures, inline and 64-token parallel `RowDecoder` batches, and corrupt-scale
  rejection), `ninfer_qwen4_exp_startup_test`, `ninfer_cli_options_test`,
  `ninfer_serve_options_test`, and `ninfer_fork_startup_options_test`.
- Real-artifact CLI smoke test on Qwen4-35B-A3B Turbo NVFP4 (`--spec mtp --draft-tokens 2`,
  `--temperature 0`, `--no-thinking`, `--no-vision`, `--max-tokens 24`): `--ple-placement host`
  loads `20.0 GiB` device weights + `10.7 GiB` Host PLE (vs `30.9 GiB` device weights + `10.9 GiB`
  Device PLE), achieves `15/15` MTP2 acceptance (`2.88 tok/step`), and produces 24/24 bit-identical
  token IDs against `--ple-placement device`.

Hardware qualification (Linux, RTX 5090 32 GiB, Qwen4-35B-A3B uncalibrated Turbo NVFP4, `--kv-dtype fp8`, 2 lanes + vision + MTP2 + 1280 MiB context pool):

- `--ple-placement auto` selects `Host` (`weights 20.9 GiB | PLE host 10.7 GiB`, `23.17 GiB` total
  GPU VRAM, 0 extra VRAM vs `disk`).
- Throughput vs `--ple-placement disk`: decode `497.4 / 366.2 tok/s` (`auto`: `497.2 / 365.6`) vs
  `426.6 / 332.1 tok/s` (+10.3% to +16.6%); long-prompt prefill `20,017.8 tok/s` (`auto`:
  `20,089.6`) vs `17,144.9 tok/s` (+16.8% to +17.2%).
- Bit-exactness: 96/96 identical generated token IDs across both prompts (`host` vs `disk`).
- Costs: `70.9 s` startup vs `45.1 s` for `disk` (+25.8 s one-time table load/validation) and
  `10.73 GiB` Host RAM.

Open hardware qualification: `U4Z8_G16_FP16` real-artifact Host PLE run.

### Fork extension: Live PLE residency eviction/reclaim & Supervisor VRAM control

Added zero-restart live `Device PLE <-> Host PLE` residency transitions in `ninfer-serve` and
1-click / optional automatic VRAM-pressure step-down controls in `ninfer-supervisor`:

- **Engine & `qwen4_exp`**:
  - Decoupled `DevicePleTable` GPU backing into its own independently freeable `DeviceBuffer`
    (`ModelShard::evict_ple_to_host`, `ModelShard::reclaim_ple_to_device`) and added direct
    VRAM <-> Host RAM transfer paths on `ple::host::Table` (NF4 and U4Z8, zero disk I/O).
  - Reserved dual-mode PLE staging up front on discrete single-rank GPUs so live `Device <-> Host`
    transitions require no `persistent_` or `context_` reallocation.
  - Added `Engine::ple_residency_status()` and `Engine::set_ple_residency(PlePlacement)` executing
    at Engine quiescence: enforces 8 GiB Host RAM reserve on eviction and desktop reserve +
    headroom on reclaim, refuses eviction when `ple_engram_v1` overlays / DFlash2 / lookup drafts
    are active, clears cached KV prefixes before CUDA Graph re-capture, and rolls back cleanly on
    failure. All mounted non-engram overlays (`subspace_v1`, `lora_v1`, `kb_cartridge_v1`) and
    HTTP server state survive intact.
- **Serving (`/admin/vram`)**:
  - `GET /admin/vram` publishes `tiers: [{name: "ple", released, held_bytes, min_bytes, max_bytes,
    reclaimable_bytes, host_bytes}]`, `release: {supported, reason}`, `last_transition`, and
    `last_reason`.
  - Added `POST /admin/vram/release` and `POST /admin/vram/reclaim`.
- **Supervisor (`ninfer-supervisor`)**:
  - Added loopback + `X-NInfer-Supervisor: 1` endpoints `POST /api/vram/release`,
    `POST /api/vram/reclaim`, and `POST /api/vram/policy`.
  - Added compact PLE residency bar on the Monitor GPU memory card with 1-click Free/Restore button
    and persisted optional `Auto-evict under VRAM pressure` toggle (`vram_policy` in
    `supervisor.json`). Auto-pressure runs in `Collector::observe_loop()` (1 Hz, even with no
    browser open), debounces sustained reserve breach before evicting (`reason: "auto_pressure"`),
    reclaims only after headroom returns for the cooldown window, and never overrides a manual
    release.

Verification (Windows 11, MSVC 19.51, CUDA 13.3, RTX PRO 6000 Blackwell):

- Unit tests pass: `ninfer_supervisor_test` (including `AutoPleEvictionController` state machine,
  config JSON round-trip, and `/admin/vram/release|reclaim` proxy round-trip),
  `ninfer_supervisor_dashboard_test`, `ninfer_ple_disk_prepare_host_test`,
  `ninfer_qwen4_exp_startup_test`, `ninfer_qwen4_exp_packed_prefill_test`, and
  `ninfer_http_overlays_test`.
- Live E2E `ninfer-serve` verification on Qwen4-35B-A3B Turbo NVFP4 (`--spec mtp --draft-tokens 2`,
  `--no-vision`, `--desktop-reserve 8GiB`):
  - `POST /admin/vram/release`: `5,987 ms` engine (`6,009 ms` wall), NVML `memory.used` dropped
    **`-11,112 MiB` (`-10.85 GiB`)** immediately (`held_bytes: 0`, `host_bytes: 10.73 GiB`).
  - `POST /admin/vram/reclaim`: `3,157 ms` engine (`3,185 ms` wall), NVML `memory.used` restored
    `+11,102 MiB` (`-10 MiB` net vs initial, zero leak; idempotent repeat returns `changed: false`).
  - Greedy `/v1/chat/completions` (`temperature: 0`, 35 completion tokens) matched identically across
    Device PLE #1 -> Host PLE -> Device PLE #2.

Open verification: Linux build, RTX 5090 live release/reclaim run, `U4Z8_G16_FP16` live D2H/H2D
transfer, and end-to-end Supervisor auto-pressure trigger under synthetic GPU load.

### Fork optimization & serving fix: Compact grammar mask upload skip & System One telemetry/cancellation

Integrated two independent improvements on top of `workstation` (`60192b0f4`):

- **Compact grammar mask upload & VRAM slot caching (`src/text/grammar.{h,cpp}`, `src/models/common/grammar_mask_upload.h`, `src/runtime/executor/{contract.h,protocol.cpp}`, `qwen4_exp`, `qwen3_5`, `glm5next`, `inkling2`)**:
  - Replaced unconditional per-position full-vocabulary bitmask uploads (~31 KiB/position) with a
    three-mode `GrammarMaskBatch` / `DecisionInput::Row` (`constrained_positions`, `broadcast_key`,
    `words`) contract and per-lane `GrammarMaskUploadCache` with zero CUDA kernel changes:
    1. **Unconstrained (`constrained_positions == 0`)**: when XGrammar `FillNextTokenBitmask`
       returns false and no `GrammarStateConstraint` filters the mask, emits 0 words, uploads 0
       bytes, and clears `SamplingMask{nullptr, 0}` / `allowed = nullptr`.
    2. **Broadcast + VRAM slot cache (`broadcast_key >= 2`)**: when every reachable non-dead draft
       position shares one identical constrained mask (verified by `std::memcmp`, with position-0
       interning so rejected speculative transitions never evict reasoning-prefix masks such as
       `<think>`), emits one mask (`stride = 0`), uploads once on cache miss, and uploads 0 bytes
       on subsequent rounds while the key stays resident in lane slot `(b, 0)`.
    3. **Mixed per-position (`broadcast_key == 0`)**: compacts only constrained positions in
       ascending order, coalesces contiguous H2D runs, and fills unconstrained slots on-device via
       `cudaMemsetAsync(..., 0xFF)` (cached under `kAllOnesGrammarMaskKey = 1`).
  - Preserves exact token-mask semantics, draft lookahead acceptance/rollback, `dead_positions`,
    `mask_positions`, and exact H2D `mask_upload_bytes` reporting, plus CUDA Graph stream-order
    safety via disjoint pinned `SamplingConfig` staging (`sampling_ingress()` tail in `qwen4_exp`,
    `host_sampling_update` in `qwen3_5`, `sampling_config_staging` in `glm5next`/`inkling2`, and
    direct pre-ingress writes before fused `start_target` in `inkling2`). Distributed wire framing
    and `WorkContract::payload_capacity` (+12 B/row) are updated in lockstep.
- **System One prefix telemetry deduplication & clean cancellation settlement (`src/serve/typesafe_systemone*.{h,cpp}`)**:
  - Added `SystemOneOutcomeAccumulator` so multi-branch fan-out records deduplicated billed
    `prompt_tokens` (unchanged HTTP `usage.input_tokens` billing), sums actual GPU
    `computed_prefill_tokens`, and reports only the primary branch's inter-request
    `reused_prompt_tokens` (with Wave-0 fallback if cancelled before the primary branch runs),
    guaranteeing `0 <= prefix_cache_hit_tokens <= prompt_tokens`,
    `prefix_cache_hit_tokens + computed_prefill_tokens == prompt_tokens` on completed requests, and
    `prefix_reuse_path = Checkpoint` iff `reused > 0`.
  - Settled client disconnects / `FinishReason::Cancelled` across branch waves, escalations, and
    Box greedy/confidence reads cleanly as `FinishReason::Cancelled` / HTTP 499 instead of logging
    spurious internal 500 errors (`"System One branch returned no candidate distribution"`), while
    isolating sibling-error aborts (`wave_aborted`) from client cancellation and suppressing
    premature `request_rejected` entries on extra-worker errors while branch 0 drains.

Source integration & Windows verification (Windows 11, MSVC 19.51, CUDA 13.3 `sm_120a`, Release, Ninja):

- Built 11 targets cleanly (`ninfer-serve`, `ninfer`, `ninfer_grammar_test`,
  `ninfer_grammar_mask_upload_test`, `ninfer_typesafe_schema_test`, `ninfer_request_log_test`,
  `ninfer_supervisor_test`, `ninfer_qwen_tool_constraints_test`, `ninfer_qwen_frontend_test`,
  `ninfer_qwen4_exp_packed_prefill_test`, `ninfer_http_overlays_test`).
- All 9/9 unit CTests pass (`13.29 s` total, `CUDA_VISIBLE_DEVICES=-1`):
  - `ninfer_grammar_test` (`0.15 s`): unconstrained skip, mixed draft windows, `<think>` broadcast
    dedup & rollback stability, dead-position compact batches.
  - `ninfer_grammar_mask_upload_test` (`0.14 s`): custom `GrammarStateConstraint` soundness,
    200-position Qwen `<think>` broadcast -> 1-mask / 99.5% upload skip vs bit-exact oracle,
    `<tool_call>` JSON entry/invalidation, mixed unconstrained+constrained cache protocol.
  - `ninfer_typesafe_schema_test` (`0.65 s`), `ninfer_request_log_test` (`0.45 s`),
    `ninfer_supervisor_test` (`8.28 s`): deduplicated multi-branch prefix invariants, Wave-0
    `!have_primary_` fallback, cancelled branch/box settlement, and Supervisor `ClientActivityLog`.
  - `ninfer_qwen_frontend_test` (`1.13 s`), `ninfer_qwen_tool_constraints_test` (`0.29 s`),
    `ninfer_qwen4_exp_packed_prefill_test` (`0.63 s`), `ninfer_http_overlays_test` (`0.45 s`).

Open hardware qualification: live GPU E2E `ninfer-serve` verification of thinking+tools
`mask_upload_bytes` reduction and System One cold/warm/cancelled request logs on RTX PRO 6000
Blackwell (deferred because the shared workstation GPU had `20.84 GiB` free VRAM, below the
`31 GiB` safety threshold required to launch an isolated Host-PLE test server without encroaching
on the desktop reserve), Linux build, distributed protocol build/test, and RTX 5090 qualification.

### Fork extension: Native GemmaEmbedding2 (`embeddinggemma-2`) encoder engine, serving & sidecars

Added native `GemmaEmbedding2` bidirectional encoder support across conversion, Blackwell
`sm_120a` CUDA Ops, Engine runtime, HTTP serving, benchmarking, and Supervisor sidecar
co-residency on top of `workstation` (`60df4c307`):

- **Public API, Converter & Gemma4 Tokenizer (`include/ninfer/{engine,types}.h`, `include/ninfer/ops/{bidirectional_attention,linear_geglu,pooling}.h`, `src/text/tokenizer.{h,cpp}`, `tools/convert{,_gemma_embedding2}.py`, `tools/convert/sources/gguf.py`)**:
  - Added `EnginePurpose::Embedding`, `EmbeddingRequest`/`EmbeddingResult`/`EmbeddingHandle`,
    `GemmaEmbedding2` v3 artifact spec (413 logical / 341 packed physical BF16 text tensors,
    271.0M active params, trained context `8,192`, native `768`-dim output with Matryoshka
    truncation), GGUF v3 Q8_0/F32 source reader + BF16 `.ninfer` converter, and native `gemma4`
    BPE tokenizer (`vocab=262,144`, `Replace(" " -> "▁")`, `add_space_prefix=false`,
    `[<bos>=2] + tokens + [<eos>=1]`).
- **Blackwell `sm_120a` CUDA Ops (`src/ops/`)**:
  - Added scaled BF16 embedding lookup, direct-scale & unweighted/prescaled RMSNorm + post-RMSNorm
    residual add, GeGLU tanh-GELU (`linear_geglu` `n4096_k512`), 7 BF16 linear shapes
    (`n512_k512`, `n512_k1024`, `n512_k2048`, `n768_k512`, `n2048_k512`, `n3072_k512`,
    `n12288_k512`), fused QKV RMSNorm + split-half NeoX RoPE (`qkv_split.cu`), ragged mean-pooling
    + L2 normalization (`pooling.cu`), and bidirectional varlen FlashAttention
    (`bidirectional_attention` for `D=256, Hq=4, Hkv=2` symmetric SWA `|q - k| <= 512` and
    `D=512, Hq=4, Hkv=1` full attention, attention scale `1.0`, zero recapture across varying
    `DeviceRaggedBatch` shapes).
- **Model Runtime & `EmbeddingCore` (`src/models/gemma_embedding2/`, `src/runtime/engine/embedding_core.h`)**:
  - Implemented `GemmaEmbedding2` `Program` with 9 captured CUDA Graph buckets (`32..8192` tokens)
    plus eager fallback for oversized single sequences, dynamic ragged coalescing + automatic
    batch splitting across `max_batch_tokens` (`8192` default), deterministic fatal-batch failure
    publication before waking callers, and designated `AttentionHeadGeometry` initialization
    (corrected during integration after GPU test verification caught positional field transposition
    in `swa_geometry`/`full_geometry`).
- **Serving, Supervisor & Benchmark (`src/serve/{embedding_service,openai_embeddings,ollama_embed}.{h,cpp}`, `apps/ninfer-supervisor/sidecar_manager.{hpp,cpp}`, `bench/bench_embed.cpp`)**:
  - Added `POST /v1/embeddings` (OpenAI `float`/`base64`, pre-tokenized integer arrays, Matryoshka
    `dimensions`, strict overflow HTTP 400), `POST /api/embed` (Ollama wire format, `truncate`
    default `true`, Matryoshka `dimensions`), `--max-batch-tokens`, generation/embedding endpoint
    isolation (HTTP 400 cross-route rejection), Supervisor `sidecars[]` co-residency management
    with validated sidecar IDs / port-collision guards / readiness gating, and `ninfer_bench_embed`.

Windows RTX PRO 6000 Blackwell qualification (Windows 11, MSVC 19.51, CUDA 13.3 `sm_120a`,
Release, Ninja, `embeddinggemma_2_bf16.ninfer`):

- **Build & Unit / GPU Oracle Tests (all PASS):**
  - Built all 12 targets (`ninfer-serve`, `ninfer`, `ninfer-supervisor`, `ninfer_bench_embed`,
    plus all 8 test executables).
  - CPU suites (8/8 PASS): `ninfer_gemma4_tokenizer_test` (exact real-artifact token counts
    `s1=15, s2=33, s3=1629, s4=3`), `ninfer_gemma_embedding2_test --host`,
    `ninfer_embeddings_http_test`, `ninfer_supervisor_test`, `ninfer_cli_options_test`,
    `ninfer_fork_startup_options_test`, `ninfer_http_overlays_test`, and
    `ninfer_supervisor_dashboard_test`.
  - GPU FP64 op oracles: `ninfer_embedding_ops_test` — **10/10 suites PASS (`total_failures=0`)**,
    including `bidirectional_attention` (`worst_abs=2.51e-3, worst_rel_l2=2.36e-3`) and
    `cuda_graph_replay` (3 varying `DeviceRaggedBatch` replays, 0 recaptures).
  - Real-artifact GPU model test: `ninfer_gemma_embedding2_test --gpu` — **PASS** (incl. CUDA
    Graph vs `use_cuda_graph=false` eager parity).
- **Live Server E2E Parity & Contracts (`ninfer-serve`, `max_model_len=8192`):**
  - Startup: `4.25 s` wall (including all 9 CUDA Graph captures); `/admin/vram` Engine allocations
    `870.7 MB` (`542.0 MB` BF16 weights + `328.7 MB` workspace, `1.25 MB` pinned host I/O); NVML
    delta `+1,305 MiB` incl. CUDA context (fully released on shutdown).
  - Numerical parity on all 4 reference prompts vs FP64 Python oracle (dequantized Q8_0 GGUF) and
    live Ollama `embeddinggemma-2:latest` (`Q8_0`):
    - `s1` (`15` tok): `cos = 0.999984345` vs FP64 oracle (`max_abs = 9.67e-4`), `0.999921182` vs Ollama.
    - `s2` (`33` tok): `cos = 0.999974771` vs FP64 oracle (`max_abs = 8.32e-4`), `0.999894694` vs Ollama.
    - `s3` (`1,629` tok SWA boundary): `cos = 0.999980338` vs FP64 oracle (`max_abs = 8.94e-4`), `0.999930824` vs Ollama.
    - `s4` (`3` tok): `cos = 0.999985737` vs FP64 oracle (`max_abs = 9.94e-4`), `0.999931651` vs Ollama.
    - `/v1/embeddings` vs `/api/embed`: `0.00e+00` max diff; unit L2 norm `1.00000001..1.00000007`.
  - Contracts: ragged batch `[s1, s2, s3, s4]` vs solo batch-1 **`cos = 1.000000000` (`0.00e+00`
    max diff)**; Matryoshka `128/256/512/768` (`max_abs <= 3.59e-8`, unit norm); `base64`
    bit-exact IEEE-754 `float32` (`0.00e+00`); pre-tokenized integer arrays (`0.00e+00` single,
    `cos = 1.000000000` batch); overflow `11,241 > 8,192` tok (`HTTP 400` on `/v1/embeddings` and
    `/api/embed truncate:false`, `HTTP 200` with `8,192` tok on `truncate:true`); oversized
    batch-128 (`40,082` tok split across `T_cap=8,192`, `cos = 1.000000000` vs solo); and
    `POST /v1/chat/completions` -> `HTTP 400` isolation.
- **Paired Head-to-Head Benchmark vs Ollama (`embeddinggemma-2:latest` Q8_0) on RTX PRO 6000:**
  - Single-query server latency (`22 / 79 / 308 / 1,230` tok): NInfer `/api/embed` `total_duration`
    p50 **`1.32 / 1.63 / 3.03 / 6.20 ms`** vs Ollama **`14.19 / 16.71 / 19.16 / 42.46 ms`**
    (**`6.3x–10.8x`** faster); `ninfer_bench_embed` C++ keep-alive wall p50 **`1.93 / 2.13 / 2.76 /
    5.37 ms`** (`17 / 49 / 179 / 697` tok, OpenAI) and **`1.92 / 2.77 / 4.52 / 9.68 ms`** (Ollama).
    *(Note: non-keep-alive Python `urllib` single-query wall times observed ~10–13 ms Windows
    loopback socket overhead on short requests; server execution time and keep-alive wall times
    remain 1.3–2.8 ms.)*
  - Batch throughput (`8 / 32 / 64 / 128` docs × ~308 tok, paired `/api/embed`): NInfer
    **`180.1k / 305.8k / 320.6k / 282.9k tok/s`** (`13.9 / 32.7 / 62.5 / 141.7 ms`, OpenAI
    batch-128 `284.0k tok/s`) vs Ollama **`18.0k / 17.1k / 27.5k / 22.8k tok/s`** (`139.0 / 583.5 /
    728.0 / 1,757.3 ms`) — **`10.0x–17.8x`** higher throughput.
  - Ragged mixed batch (`64` docs, `21,788` tok): NInfer `/api/embed` **`82.2 ms` (`265.1k tok/s`,
    `778.8 docs/s`)** vs Ollama **`988.5 ms` (`22.0k tok/s`, `64.7 docs/s`)** — **`12.0x`** faster
    (OpenAI `/v1/embeddings`: `123.9 ms`, `175.9k tok/s`, `8.0x`).
  - Concurrent single-query (`8` threads × `20` reqs, `64` words): NInfer **`600.1 qps`** (`/api/embed`,
    `p50=5.97 ms`) and **`1,046.3 qps`** (`/v1/embeddings`, `p50=7.11 ms`) vs Ollama **`103.3 qps`**
    (`p50=69.18 ms`) — **`5.8x–10.1x`** higher QPS.
  - Concurrent batch saturation (`ninfer_bench_embed`, `8` threads × `batch=8 × 179 tok`):
    **`470.2k tok/s` (`2,606.5 docs/s`, `p50=22.67 ms`)** on OpenAI and **`446.6k tok/s`
    (`2,476.0 docs/s`, `p50=22.87 ms`)** on Ollama.
- **Official HF `google/embeddinggemma-2` BF16 Conversion & Paired Benchmark vs vLLM `0.32.0`:**
  - Verified native HF safetensors conversion directly on official ungated `google/embeddinggemma-2`
    (`413` `language_model.*` BF16 tensors consumed verbatim, `341` physical tensors + `2` HF
    tokenizer resources, `547.58 MiB` payload, zero converter changes). Against an independent
    HF-BF16 FP64 oracle across `s1..s4` (`15 / 33 / 1,629 / 3` tok), official HF-BF16 `.ninfer`
    achieved **`cos = 0.999985 / 0.999976 / 0.999981 / 0.999988`** (`3.4x–5.3x` lower `1 - cos`
    error than GGUF `Q8_0`-derived weights, and closer to the FP64 oracle on all 4 prompts than
    vLLM `0.32.0` BF16 at `0.999975 / 0.999965 / 0.999962 / 0.999977`).
  - Paired keep-alive `POST /v1/embeddings` benchmark on RTX PRO 6000 against vLLM `0.32.0`
    (`--runner pooling --dtype bfloat16 --language-model-only --max-model-len 8192
    --max-num-batched-tokens 16384`, run on local WSL2 loopback to avoid cross-VM socket hops;
    vLLM uses `TRITON_ATTN` without `torch.compile` or CUDA Graphs on `EmbeddingGemma2Model` and
    without `orjson`):
    - Cold ready / NVML VRAM delta: NInfer **`4.35 s`** / `~1.24 GiB` vs vLLM `62.86 s` / `+1.52 GiB`.
    - Single-query keep-alive p50 (`22 / 79 / 308 / 1,230` tok): NInfer **`1.72 / 2.12 / 3.42 /
      6.91 ms`** vs vLLM `49.30 / 52.14 / 54.72 / 65.12 ms` (**`9.4x–28.7x`**, or `6.9x–28.7x`
      vs best of 2 passes).
    - Batch `64` (`20,022` tok) & Batch `128` (`40,082` tok): NInfer **`317.0k / 317.2k tok/s`**
      (`float`, `3.76x / 3.13x` vs vLLM `84.2k / 101.2k`) and **`406.6k / 426.8k tok/s`**
      (`base64`, **`4.32x / 3.86x`** vs vLLM `94.2k / 110.4k`); Ragged `64` (`21,788` tok)
      **`270.3k`** (`float`, `3.08x`) / **`325.0k tok/s`** (`base64`, `3.67x`).
    - Concurrent `8t x 20` single (`64w`): NInfer **`1,664.0 qps`** (`p50=4.34 ms`, `max=5.71 ms`)
      vs vLLM `63.4 qps` (`p50=126.4 ms`, best pass `79.0 qps`, **`21.1x–26.2x`**).
    - Sustained `8t x batch 8` (`~314` tok): NInfer **`618.0k tok/s`** (`1,968 docs/s`,
      `p50=29.0 ms`) vs vLLM `156.2k tok/s` (`497 docs/s`, `p50=119.2 ms`, **`3.96x`**, `4.14x`
      with `base64`).

Open hardware qualification: Linux build/qualification and physical RTX 5090 qualification remain
unverified.

### Prefill Optimization Waves 1–3 & Saturated-Host Reclaim (December 2026)

Merged into `fork/workstation`:

- **Wave 1 (`b37d6da61`, PR #75) & Wave 2 (`d7f23850c`, PR #81)**: Runtime `control_host`
  reclaim/catalog fast paths, `qwen4_exp` eager/chunked prefill fixes, and host-side prefill
  scheduling improvements.
- **Wave 3 (`527142f1a`, PR #83)**: GPU prefill kernel optimizations (SM120 GDN / QSA / NVFP4
  prefill routes) + chunked prefill improvements.
  - **Windows 11 physical RTX 5090 (480 W, standard NVFP4, K8V4, `527142f1a`)**: 7/7 GPU FP64
    op-oracle suites PASS (`0` failures, `0` skips); cold prefill (`--prefill-chunk 4096`)
    `33.19k` @ 8K, `31.48k` @ 32K, `30.50k` @ 63K (vs `~19.3k` pre-wave baseline `30151ce77`);
    `--prefill-chunk 2048` `27.32k / 29.57k / 28.71k`; 48/48 bit-exact eager-vs-graph parity at
    12.4K and 49.9K. *(Pre-existing standard-artifact/K8V4 acceptance gate remains open.)*
  - **Linux RTX PRO 4500 SE (82-SM, 165 W, turbo NVFP4, `527142f1a`)**: `+33%` cold `~86K` prefill
    (`11.0K -> 14.6K tok/s`), `1.4x` cached `~82K` TTFT (`36.5 -> 25.8 ms`), `1.19x` 127K prefill
    under 2 live decode lanes (`12.3 -> 10.3 s`), clean turbo quality check.
  - **Linux RTX 5090 (32 GB, Host PLE, turbo NVFP4, `527142f1a`)**: Clean quality check, `+35%`
    concurrent decode lanes under 127K (`67 -> 90–92 tok/s`), `1.22x` cached TTFT (`30.0 -> 24.5
    ms`), `--prefill-chunk 4096` vs `2048` lifted Host-PLE cold `~86K` prefill `19.6K -> 21.2K`
    (`+8%`).
- **Track A (`perf/saturated-host-reclaim`, source integration)**:
  - Saturated-Host same-tier demotion batching in `ResourceManager::reclaim()` (removes the
    `action.host_victims.empty()` barrier while strictly preserving priority ceiling, revocation
    rights, and admission budgets), plus bounded 32-page cold-only headroom expansion on both
    `ReclaimPurpose::Execution` and `ReclaimPurpose::FreshAdmission` (single-cohort
    `expand_demotion_for_headroom(..., allow_extra_host=true)` and multi-cohort cold KV combining
    via `demotion_kv_pages`, strictly cold-only so reused/hot Host cache is never evicted for
    headroom).
  - Stateless `control_host` CPU reductions: eliminate redundant second `host_victims_in_order()`
    when single-part Host selection already matches, preserve `CachedRelations` via exact `O(N)`
    subset projection across pure victim erasures, replace `std::map<std::vector<uint32_t>, Group>`
    in `PhysicalReclaim` with a hashed table + deterministic final sort, and scope
    `ScopedEvaluation` across reclaim retries in `EngineCore`.
  - MSVC `14.44` `C2326` lambda-capture fixes in `bidirectional/launch.cu` and
    `gated_residual/mix/fp8/rtx5090/up_tma.cuh`.
  - Track A.2 records execution and admission reclaim, capture processing, candidate lookup,
    demotion outcomes and batching stops. Capture preservation reuses the last exact Host
    placement result within one synchronous search and avoids repeated release-credit queries.
    The existing reuse priority, waiting and admission limits continue to apply.
  - Hardware qualification on live saturated-Host workloads remains pending live server testing.

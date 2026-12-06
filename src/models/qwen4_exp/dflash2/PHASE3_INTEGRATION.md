# Phase-3 Integration Checklist: Native Causal DFlash2 (`K=7`) into `qwen4_exp`

This checklist lists the exact minimal hooks needed in Phase 3 to wire `ninfer_qwen4_dflash2`
(`src/models/qwen4_exp/dflash2/`) and `tools/convert/dflash2_qwen4.py` into `qwen4_exp/program/`
and `official_recipes.py` after all parallel tracks merge.

## 1. CMake Wiring
- `src/ops/CMakeLists.txt`: already includes `dflash2/sources.cmake`.
- `src/models/CMakeLists.txt`: already includes `qwen4_exp/dflash2/sources.cmake` (`ninfer_qwen4_dflash2`).
- Link `ninfer_qwen4_dflash2` into `ninfer_model_execution` (1 line in `src/models/qwen4_exp/execution_sources.cmake`).

## 2. Config & Weight Binding (`src/models/qwen4_exp/{config,load,execution/parameters}.*`)
1. `config.h` / `config.cpp`:
   - Add `std::optional<dflash2::DrafterConfig> dflash2;` to `qwen4_exp::Config`.
   - When `options.speculative == SpeculativeBackend::DFlash2`, call
     `dflash2::parse_drafter_config(directory.component("dflash2"), out.text)`.
2. `load/weights.cpp`:
   - Bind `dflash2/*` parameters (sharing `dflash2/token_embedding` with `text/token_embedding`,
     `dflash2/output_head` with `text/output_head` or `proposal/head`, and
     `dflash2/layers/{l}/attention/context_{key,value}` with `key/value`).
3. `state/state_image.cpp`:
   - When `config.dflash2` is active, reserve `plan_cyclic_kv_cache(builder, 5, 2048, 2, 128, KvCacheStorage::BFloat16)`
     (`10 MiB` per request state image).

## 3. Target Feature Capture (`src/models/qwen4_exp/execution/text.cpp`)
- In `TextRun::mixer(std::uint32_t i, ...)` right after `attention_hc` populates `roots_.input`:
  ```cpp
  if (execution_.dflash2_features.data && parameters_.dflash2_drafter) {
      parameters_.dflash2_drafter->capture_feature(i, roots_.input, execution_.dflash2_features, cuda_);
  }
  ```
  This captures `[2048, M]` at layers `20, 24, 28, 32, 36` (immediately after `target_layer_ids = [19, 23, 27, 31, 35]`).

## 4. Single-Graph Proposal + Verify + Commit (`src/models/qwen4_exp/program/**`)
- **Resident Device PLE advantage on RTX PRO 6000 (96 GB):**
  - No host PLE handoff stall! Capture **Context Catch-Up (`append_context`) -> `drafter.propose(K=7)` -> `prepare_verify_ids` -> Device PLE lookup -> 40L Target Verify (`M = 8*B`) -> `accept_dflash` -> Optimistic Commit** inside ONE unbroken CUDA Graph!
  - `drafter.attention_graph_profile(bucket, batch, width, cuda.multiprocessor_count())` is invariant across all buckets `K2..M1` when `window = 2048`, so the DFlash2 sub-graph needs ZERO bucket re-patching across 0..1M context!
  - Wire `--lookup-draft` by passing `&lookup_assist` (`LookupAssistMode::FallbackWhenLowConfidence` or `PreferLookupWhenMatched`) directly into `drafter.propose(...)` for zero-sync hybrid prompt-copy acceleration.

## 5. Converter Integration (`tools/convert/official_recipes.py` & `tools/convert/qwen4_exp.py`)
- Import `attach_dflash2_to_qwen4_model`, `apply_dflash2_recipe`, and `parse_dflash2_config` from `tools/convert/dflash2_qwen4.py`.
- Accept `"dflash2"` in `components` with `--source dflash2=<path-to-RadixArk/Qwen4-35B-A3B-Dflash2>`.
- Call `apply_dflash2_recipe(model, recipe, quant_mode="q8")` (or `"fp8"` for cold-L2 FP8 on PRO 6000).

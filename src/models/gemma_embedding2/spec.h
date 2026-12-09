#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer::models::gemma_embedding2::spec {

// ============================================================================
// Architecture & V3 Component Identity
// ============================================================================

inline constexpr std::string_view kArchitecture = "GemmaEmbedding2";
inline constexpr std::string_view kModelType    = "gemma_embedding2";
inline constexpr std::string_view kComponent    = "text";

// ============================================================================
// Canonical Mathematical Constants (google/embeddinggemma-2, verified in #508)
// ============================================================================

inline constexpr std::uint32_t kVocabSize                = 262144;
inline constexpr std::uint32_t kHiddenSize               = 512;
inline constexpr std::uint32_t kIntermediateSize         = 2048;
inline constexpr std::uint32_t kNumHiddenLayers          = 24;
inline constexpr std::uint32_t kNumAttentionHeads        = 4;
inline constexpr std::uint32_t kSwaNumKeyValueHeads      = 2;
inline constexpr std::uint32_t kFullNumKeyValueHeads     = 1;
inline constexpr std::uint32_t kSwaHeadDim               = 256;
inline constexpr std::uint32_t kFullHeadDim              = 512;
inline constexpr std::uint32_t kFullAttentionInterval    = 6;
inline constexpr std::uint32_t kSwaLayerCount            = 20;
inline constexpr std::uint32_t kFullLayerCount           = 4;
inline constexpr std::uint32_t kHiddenSizePerLayerInput  = 512;
inline constexpr std::uint32_t kOutputDim                = 768;
inline constexpr std::uint32_t kTrainedContextLength     = 8192;
inline constexpr std::uint32_t kMaxPositionEmbeddings    = 262144;

// Symmetric bidirectional SWA half-window radius: visible keys satisfy |q - k| <= 512
// ([q - 512, q + 512] inclusive = 1,025 tokens total, NOT 1,024).
// Note: HF stores sliding_window = 512; GGUF stores sliding_window = 1024 with
// LLAMA_SWA_TYPE_SYMMETRIC (half = 1024 / 2 = 512). Our v3 config key `sliding_window_half`
// always stores the exact inclusive half-window radius (512).
inline constexpr std::int32_t kSlidingWindowHalf = 512;

// Full-head split-half NeoX (rotate_half) RoPE bases (n_rot = head_dim).
inline constexpr float kRopeThetaLocal  = 10000.0F;
inline constexpr float kRopeThetaGlobal = 1000000.0F;

// Explicit attention score scale = 1.0 (NOT 1/sqrt(D)), no logit softcap.
inline constexpr float kAttentionScale = 1.0F;

// RMSNorm: direct scale w (NOT 1 + w), computed in FP32, BF16/FP32 storage only (never FP16:
// weights reach 87.5 in attn_norm and 52.75 in per_layer_proj_norm).
// v_norm is unweighted (with_scale = false) with the same eps.
inline constexpr float kRmsNormEps          = 1.0e-6F;
inline constexpr bool kRmsNormUnitOffset    = false;
inline constexpr bool kValueNormUnweighted  = true;

// Embedding & projection-only PLE scales:
//   x_0 = token_embd[ids] * sqrt(512)
//   ple = RMSNorm(reshape((W_ple_model_proj @ x_0) * (1 / sqrt(512)), [T, 24, 512]), per_layer_proj_norm)
// There is NO per_layer_token_embd and NO 1/sqrt(2) blend.
inline constexpr float kEmbeddingScale    = 22.627416997969522F; // sqrt(512.0)
inline constexpr float kPleModelProjScale = 0.04419417382415922F; // 1.0 / sqrt(512.0)

// L2 normalization floor: v / max(||v||_2, kL2NormEps) (matches F.normalize eps=1e-12).
inline constexpr float kL2NormEps = 1.0e-12F;

// Canonical Gemma4 tokenizer special token IDs. Every text input is wrapped as
// [<bos>=2] + tokens + [<eos>=1]; mean pooling includes <bos> and <eos> (excluding padding).
inline constexpr std::int32_t kPadTokenId  = 0;
inline constexpr std::int32_t kEosTokenId  = 1;
inline constexpr std::int32_t kBosTokenId  = 2;
inline constexpr std::int32_t kUnkTokenId  = 3;
inline constexpr std::int32_t kMaskTokenId = 4;
inline constexpr bool kAddBosToken         = true;
inline constexpr bool kAddEosToken         = true;

// Trained Matryoshka truncation dimensions (runtime allows any 1 <= d <= output_dim,
// slicing v[:d] and re-applying L2 normalization).
inline constexpr std::array<std::uint32_t, 4> kMatryoshkaDims{128, 256, 512, 768};

// Default runtime CUDA Graph bucket ladder and batch caps.
inline constexpr std::uint32_t kDefaultMaxBatchTokens = 8192;
inline constexpr std::uint32_t kDefaultMaxBatchSeqs   = 256;
inline constexpr std::array<std::int32_t, 9> kDefaultGraphBuckets{
    32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
};

// Exact tensor counts for the 24-layer text encoder (audio/vision towers excluded at conversion):
//   5 non-layer + 17 * 24 per-layer = 413 logical parameters.
//   With QKV packed into 1 parent and FFN gate+up packed into 1 parent per layer:
//   5 non-layer + 14 * 24 per-layer = 341 physical tensor objects.
inline constexpr std::size_t kTotalLogicalParameters     = 413;
inline constexpr std::size_t kTotalPhysicalTensorObjects = 341;

[[nodiscard]] constexpr bool is_full_attention_layer(std::uint32_t layer_index) noexcept {
    return (layer_index % kFullAttentionInterval) == (kFullAttentionInterval - 1);
}

// ============================================================================
// V3 Artifact JSON Config Keys (`components["text"]["config"]`)
// ============================================================================

namespace config_keys {

inline constexpr std::string_view kArchitectures            = "architectures";
inline constexpr std::string_view kModelType                = "model_type";
inline constexpr std::string_view kVocabSize                = "vocab_size";
inline constexpr std::string_view kHiddenSize               = "hidden_size";
inline constexpr std::string_view kIntermediateSize         = "intermediate_size";
inline constexpr std::string_view kNumHiddenLayers          = "num_hidden_layers";
inline constexpr std::string_view kNumAttentionHeads        = "num_attention_heads";
inline constexpr std::string_view kSwaNumKeyValueHeads      = "swa_num_key_value_heads";
inline constexpr std::string_view kFullNumKeyValueHeads     = "full_num_key_value_heads";
inline constexpr std::string_view kSwaHeadDim               = "swa_head_dim";
inline constexpr std::string_view kFullHeadDim              = "full_head_dim";
inline constexpr std::string_view kSlidingWindowHalf        = "sliding_window_half";
inline constexpr std::string_view kLayerTypes               = "layer_types";
inline constexpr std::string_view kRopeThetaLocal           = "rope_theta_local";
inline constexpr std::string_view kRopeThetaGlobal          = "rope_theta_global";
inline constexpr std::string_view kAttentionScale           = "attention_scale";
inline constexpr std::string_view kRmsNormEps               = "rms_norm_eps";
inline constexpr std::string_view kHiddenSizePerLayerInput  = "hidden_size_per_layer_input";
inline constexpr std::string_view kOutputDim                = "output_dim";
inline constexpr std::string_view kPooling                  = "pooling";
inline constexpr std::string_view kL2Normalize              = "l2_normalize";
inline constexpr std::string_view kTrainedContextLength     = "trained_context_length";
inline constexpr std::string_view kMaxPositionEmbeddings    = "max_position_embeddings";
inline constexpr std::string_view kPadTokenId               = "pad_token_id";
inline constexpr std::string_view kBosTokenId               = "bos_token_id";
inline constexpr std::string_view kEosTokenId               = "eos_token_id";
inline constexpr std::string_view kUnkTokenId               = "unk_token_id";
inline constexpr std::string_view kAddBosToken              = "add_bos_token";
inline constexpr std::string_view kAddEosToken              = "add_eos_token";

// Enumerated string values inside config:
inline constexpr std::string_view kLayerTypeSliding = "sliding_attention";
inline constexpr std::string_view kLayerTypeFull    = "full_attention";
inline constexpr std::string_view kPoolingMean      = "mean";

} // namespace config_keys

// ============================================================================
// V3 Frontend Resource Roles & Canonical Object IDs (`components["text"]["resources"]`)
// ============================================================================

namespace resources {

inline constexpr std::string_view kTokenizerRole       = "tokenizer.json";
inline constexpr std::string_view kTokenizerConfigRole = "tokenizer_config.json";

inline constexpr std::string_view kTokenizerObjectId       = "r.tokenizer";
inline constexpr std::string_view kTokenizerConfigObjectId = "r.tokenizer_config";

} // namespace resources

// ============================================================================
// V3 Logical Parameter Binding Names (`root["bindings"]`)
// ============================================================================
//
// Format / Layout contract (v1 pure BF16):
//   - All weight & norm tensors: format="bf16", layout="contiguous_le_v1"
//   - Per-layer output scales (`layer_output_scale`, shape [1]): format="fp32", layout="contiguous_le_v1"
//   - All projection `uses` entries: activation_policy="A16Only"

namespace bindings {

// Non-layer logical bindings (5 tensors):
inline constexpr std::string_view kEmbedding          = "text/embedding";            // [V, H]
inline constexpr std::string_view kPerLayerModelProj  = "text/per_layer_model_proj"; // [L * H_ple, H]
inline constexpr std::string_view kPerLayerProjNorm   = "text/per_layer_proj_norm";  // [H_ple]
inline constexpr std::string_view kFinalNorm          = "text/final_norm";           // [H]
inline constexpr std::string_view kOutputProj         = "text/output_proj";          // [O, H]

// Per-layer suffixes under `text/layers/{i}/` (17 tensors per layer):
inline constexpr std::string_view kAttnInputNorm     = "attention/input_norm"; // [H]
inline constexpr std::string_view kAttnQuery         = "attention/query";      // [Hq * D, H]  (packed in attn.qkv)
inline constexpr std::string_view kAttnKey           = "attention/key";        // [Hkv * D, H] (packed in attn.qkv)
inline constexpr std::string_view kAttnValue         = "attention/value";      // [Hkv * D, H] (packed in attn.qkv)
inline constexpr std::string_view kAttnQNorm         = "attention/q_norm";     // [D]
inline constexpr std::string_view kAttnKNorm         = "attention/k_norm";     // [D]
inline constexpr std::string_view kAttnOutput        = "attention/output";     // [H, Hq * D]
inline constexpr std::string_view kAttnPostNorm      = "attention/post_norm";  // [H]
inline constexpr std::string_view kFfnInputNorm      = "ffn/input_norm";       // [H]
inline constexpr std::string_view kFfnGate           = "ffn/gate";             // [I, H] (packed in ffn.gate_up)
inline constexpr std::string_view kFfnUp             = "ffn/up";               // [I, H] (packed in ffn.gate_up)
inline constexpr std::string_view kFfnDown           = "ffn/down";             // [H, I]
inline constexpr std::string_view kFfnPostNorm       = "ffn/post_norm";        // [H]
inline constexpr std::string_view kPleInputGate      = "ple/input_gate";       // [H_ple, H]
inline constexpr std::string_view kPleProj           = "ple/proj";             // [H, H_ple]
inline constexpr std::string_view kPlePostNorm       = "ple/post_norm";        // [H]
inline constexpr std::string_view kLayerOutputScale  = "layer_output_scale";   // [1] FP32

[[nodiscard]] inline std::string layer_binding(std::uint32_t layer, std::string_view suffix) {
    std::string out = "text/layers/";
    out += std::to_string(layer);
    out.push_back('/');
    out.append(suffix);
    return out;
}

} // namespace bindings

// ============================================================================
// Canonical V3 Physical Parent Object IDs (`root["objects"]`)
// ============================================================================
//
// Packed parents use `parts` in `bindings` with contiguous row ranges:
//   - `w.l{i}.attn.qkv`: shape [(Hq + 2 * Hkv) * D, H], row order [query; key; value]
//       SWA:  [2048, 512] -> query [0, 1024*512), key [1024*512, 1536*512), value [1536*512, 2048*512)
//       Full: [3072, 512] -> query [0, 2048*512), key [2048*512, 2560*512), value [2560*512, 3072*512)
//   - `w.l{i}.ffn.gate_up`: shape [2 * I, H] = [4096, 512], row order [gate; up]
//       gate [0, 2048*512), up [2048*512, 4096*512)

namespace objects {

// Non-layer parent objects (5):
inline constexpr std::string_view kEmbedding         = "w.text.embedding";
inline constexpr std::string_view kPerLayerModelProj = "w.text.per_layer_model_proj";
inline constexpr std::string_view kPerLayerProjNorm  = "w.text.per_layer_proj_norm";
inline constexpr std::string_view kFinalNorm         = "w.text.final_norm";
inline constexpr std::string_view kOutputProj        = "w.text.output_proj";

// Per-layer parent object suffixes under `w.l{i}.` (14 per layer):
inline constexpr std::string_view kAttnInputNorm    = "attn.input_norm";
inline constexpr std::string_view kAttnQkv          = "attn.qkv"; // packed [query; key; value]
inline constexpr std::string_view kAttnQNorm        = "attn.q_norm";
inline constexpr std::string_view kAttnKNorm        = "attn.k_norm";
inline constexpr std::string_view kAttnOutput       = "attn.output";
inline constexpr std::string_view kAttnPostNorm     = "attn.post_norm";
inline constexpr std::string_view kFfnInputNorm     = "ffn.input_norm";
inline constexpr std::string_view kFfnGateUp        = "ffn.gate_up"; // packed [gate; up]
inline constexpr std::string_view kFfnDown          = "ffn.down";
inline constexpr std::string_view kFfnPostNorm      = "ffn.post_norm";
inline constexpr std::string_view kPleInputGate     = "ple.input_gate";
inline constexpr std::string_view kPleProj          = "ple.proj";
inline constexpr std::string_view kPlePostNorm      = "ple.post_norm";
inline constexpr std::string_view kLayerOutputScale = "layer_output_scale";

[[nodiscard]] inline std::string layer_object(std::uint32_t layer, std::string_view suffix) {
    std::string out = "w.l";
    out += std::to_string(layer);
    out.push_back('.');
    out.append(suffix);
    return out;
}

} // namespace objects

// ============================================================================
// V3 `uses` Input Locations (`root["uses"]`)
// ============================================================================

namespace uses_inputs {

inline constexpr std::string_view kEmbeddingScaled = "text/embedding_scaled";
inline constexpr std::string_view kPooledHidden    = "text/pooled_hidden";

inline constexpr std::string_view kAttnInput       = "attention_input";
inline constexpr std::string_view kAttnOutput      = "attention_output";
inline constexpr std::string_view kFfnInput        = "ffn_input";
inline constexpr std::string_view kFfnAct          = "ffn_act";
inline constexpr std::string_view kPleGateInput    = "ple_gate_input";
inline constexpr std::string_view kPleProjInput    = "ple_proj_input";

[[nodiscard]] inline std::string layer_input(std::uint32_t layer, std::string_view suffix) {
    std::string out = "text/layers/";
    out += std::to_string(layer);
    out.push_back('/');
    out.append(suffix);
    return out;
}

} // namespace uses_inputs

// ============================================================================
// Registered BF16 Linear & Fused GeGLU Problem Shapes ([N, K])
// ============================================================================

struct MatrixShape {
    std::int32_t n = 0;
    std::int32_t k = 0;
};

// All 7 unique BF16 `ops::linear` [N, K] shapes used by GemmaEmbedding2 (all N%64==0, K%64==0):
//   [12288,  512] : text/per_layer_model_proj
//   [ 2048,  512] : SWA  w.l{i}.attn.qkv
//   [ 3072,  512] : Full w.l{i}.attn.qkv
//   [  512, 1024] : SWA  w.l{i}.attn.output
//   [  512, 2048] : Full w.l{i}.attn.output & w.l{i}.ffn.down
//   [  512,  512] : w.l{i}.ple.input_gate & w.l{i}.ple.proj
//   [  768,  512] : text/output_proj (runs on S_cap <= 256 pooled rows)
inline constexpr std::array<MatrixShape, 7> kLinearShapes{{
    {12288, 512},
    {2048, 512},
    {3072, 512},
    {512, 1024},
    {512, 2048},
    {512, 512},
    {768, 512},
}};

// Fused GeGLU `ops::linear_geglu` [2*M, K] -> [M, T] shape:
//   [4096, 512] -> [2048, T] : w.l{i}.ffn.gate_up
inline constexpr MatrixShape kGeGluShape{4096, 512};

} // namespace ninfer::models::gemma_embedding2::spec

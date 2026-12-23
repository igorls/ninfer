#if NINFER_ENABLE_QWEN4_EXP
#include "models/qwen4_exp/overlays.h"
#endif
#include "serve/kb_cartridge.h"
#include "serve/ninfer_overlays.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer::serve;

std::string b64_encode(const std::uint8_t* data, std::size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (std::size_t i = 0; i < len; i += 3) {
        const std::uint32_t a = data[i];
        const std::uint32_t b = (i + 1 < len) ? data[i + 1] : 0U;
        const std::uint32_t c = (i + 2 < len) ? data[i + 2] : 0U;
        const std::uint32_t w = (a << 16U) | (b << 8U) | c;
        out.push_back(kAlphabet[(w >> 18U) & 63U]);
        out.push_back(kAlphabet[(w >> 12U) & 63U]);
        out.push_back(i + 1 < len ? kAlphabet[(w >> 6U) & 63U] : '=');
        out.push_back(i + 2 < len ? kAlphabet[w & 63U] : '=');
    }
    return out;
}

int expect_bad_request(std::string_view label, std::string_view body) {
    try {
        (void)parse_patch_ple_request(body);
        std::cerr << "FAIL: expected 400 for " << label << "\n";
        return 1;
    } catch (const ApiException& ex) {
        if (ex.error().status != 400) {
            std::cerr << "FAIL: expected HTTP 400 for " << label << ", got " << ex.error().status
                      << "\n";
            return 1;
        }
        return 0;
    }
}

int test_loopback() {
    int failures = 0;
    for (std::string_view ok :
         {"127.0.0.1", "127.0.1.5", "::1", "[::1]", "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1",
          "::FFFF:127.0.0.1", "localhost", "LOCALHOST"}) {
        if (!is_loopback_remote_addr(ok)) {
            std::cerr << "FAIL: expected loopback for " << ok << "\n";
            ++failures;
        }
    }
    for (std::string_view bad :
         {"", "0.0.0.0", "192.168.1.10", "10.0.0.1", "127.0.0.256", "127.0.0.1.1", "127.0.0",
          "::2", "::ffff:192.168.1.1", "example.com"}) {
        if (is_loopback_remote_addr(bad)) {
            std::cerr << "FAIL: expected non-loopback for " << bad << "\n";
            ++failures;
        }
    }
    return failures;
}

int test_parse_valid() {
    int failures = 0;
    std::array<std::uint8_t, 72> payload{};
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::uint8_t>((i * 29 + 11) & 0xff);
    }
    const std::string b64 = b64_encode(payload.data(), payload.size());

    const std::string apply_json =
        R"({"action":"apply","overlay_id":"scratch-train","invalidate_prefix_cache":false,"rows":[{"global_row":0,"nf4_b64":")" +
        b64 + R"("},{"global_row":12345678,"nf4_b64":")" + b64 + R"("}]})";
    const auto req = parse_patch_ple_request(apply_json);
    if (req.action != PatchPleRequest::Action::Apply || req.overlay_id != "scratch-train" ||
        req.invalidate_prefix_cache != false || req.rows.size() != 2 ||
        req.rows[0].global_row != 0 || req.rows[1].global_row != 12345678 ||
        req.rows[0].nf4_bytes != payload || req.rows[1].nf4_bytes != payload) {
        std::cerr << "FAIL: valid apply parse mismatch\n";
        ++failures;
    }

    const auto apply_default =
        parse_patch_ple_request(R"({"action":"apply","overlay_id":"ov1","rows":[]})");
    if (apply_default.action != PatchPleRequest::Action::Apply ||
        !apply_default.invalidate_prefix_cache || !apply_default.rows.empty()) {
        std::cerr << "FAIL: default apply parse mismatch\n";
        ++failures;
    }

    const auto rev1 = parse_patch_ple_request(
        R"({"action":"revert","overlay_id":"scratch-train","invalidate_prefix_cache":true,"rows":[]})");
    if (rev1.action != PatchPleRequest::Action::Revert || rev1.overlay_id != "scratch-train" ||
        !rev1.invalidate_prefix_cache) {
        std::cerr << "FAIL: valid revert with empty rows mismatch\n";
        ++failures;
    }

    const auto rev2 = parse_patch_ple_request(R"({"action":"revert","overlay_id":"scratch-train"})");
    if (rev2.action != PatchPleRequest::Action::Revert || !rev2.invalidate_prefix_cache) {
        std::cerr << "FAIL: valid revert without rows mismatch\n";
        ++failures;
    }
    return failures;
}

int test_parse_invalid() {
    int failures = 0;
    std::array<std::uint8_t, 71> short_buf{};
    std::array<std::uint8_t, 73> long_buf{};
    const std::string short_b64 = b64_encode(short_buf.data(), short_buf.size());
    const std::string long_b64  = b64_encode(long_buf.data(), long_buf.size());

    failures += expect_bad_request("malformed json", "{not json");
    failures += expect_bad_request("non-object", "[]");
    failures += expect_bad_request("unknown action", R"({"action":"drop","overlay_id":"x","rows":[]})");
    failures += expect_bad_request("empty overlay_id", R"({"action":"apply","overlay_id":"","rows":[]})");
    failures += expect_bad_request(
        "non-bool invalidate",
        R"({"action":"apply","overlay_id":"x","invalidate_prefix_cache":"yes","rows":[]})");
    failures += expect_bad_request("missing rows on apply", R"({"action":"apply","overlay_id":"x"})");
    failures += expect_bad_request(
        "negative global_row",
        R"({"action":"apply","overlay_id":"x","rows":[{"global_row":-1,"nf4_b64":")" + short_b64 +
            R"("}]})");
    failures += expect_bad_request(
        "overflow global_row",
        R"({"action":"apply","overlay_id":"x","rows":[{"global_row":5000000000,"nf4_b64":")" +
            short_b64 + R"("}]})");
    failures += expect_bad_request(
        "invalid base64",
        R"({"action":"apply","overlay_id":"x","rows":[{"global_row":1,"nf4_b64":"!!!bad!!!"}]})");
    failures += expect_bad_request(
        "71-byte payload",
        R"({"action":"apply","overlay_id":"x","rows":[{"global_row":1,"nf4_b64":")" + short_b64 +
            R"("}]})");
    failures += expect_bad_request(
        "73-byte payload",
        R"({"action":"apply","overlay_id":"x","rows":[{"global_row":1,"nf4_b64":")" + long_b64 +
            R"("}]})");
    failures += expect_bad_request(
        "non-array rows on revert",
        R"({"action":"revert","overlay_id":"x","rows":{}})");
    return failures;
}

int test_model_alias_and_spec_routing() {
    int failures = 0;
    ServedModelNames names;
    names.id      = "Qwen4-35B-A3B";
    names.aliases = {"qwen4", "qwen4-local"};

    // Exact base model match leaves explicit_overlays empty (server default applies).
    {
        const auto r = resolve_model_and_overlays("Qwen4-35B-A3B", names);
        if (r.public_model != "Qwen4-35B-A3B" || r.explicit_overlays.has_value()) {
            std::cerr << "FAIL: base model should not set explicit_overlays\n";
            ++failures;
        }
    }
    // Colon syntax with scale + stacking.
    {
        const auto r = resolve_model_and_overlays("Qwen4-35B-A3B:unbound-v04e@0.85+kb-2026", names);
        if (r.public_model != "Qwen4-35B-A3B" || !r.explicit_overlays ||
            r.explicit_overlays->size() != 2 || (*r.explicit_overlays)[0].id != "unbound-v04e" ||
            !(*r.explicit_overlays)[0].scale.has_value() ||
            std::fabs(*(*r.explicit_overlays)[0].scale - 0.85F) > 1e-6F ||
            (*r.explicit_overlays)[1].id != "kb-2026" ||
            (*r.explicit_overlays)[1].scale.has_value()) {
            std::cerr << "FAIL: colon stacked overlay parse mismatch\n";
            ++failures;
        }
    }
    // Plus syntax on alias.
    {
        const auto r = resolve_model_and_overlays("qwen4+unbound-v03c+stage2@0.5", names);
        if (r.public_model != "Qwen4-35B-A3B" || !r.explicit_overlays ||
            r.explicit_overlays->size() != 2 || (*r.explicit_overlays)[0].id != "unbound-v03c" ||
            (*r.explicit_overlays)[1].id != "stage2" ||
            std::fabs(*(*r.explicit_overlays)[1].scale - 0.5F) > 1e-6F) {
            std::cerr << "FAIL: plus stacked alias parse mismatch\n";
            ++failures;
        }
    }
    // Explicit :stock forces empty explicit_overlays (overrides server default).
    {
        const auto r = resolve_model_and_overlays("Qwen4-35B-A3B:stock", names);
        if (!r.explicit_overlays.has_value() || !r.explicit_overlays->empty()) {
            std::cerr << "FAIL: :stock should yield engaged empty overlay list\n";
            ++failures;
        }
    }
    // Explicit ninfer_overlays JSON.
    {
        const RequestJson body = RequestJson::parse(
            R"({"ninfer_overlays":[{"id":"unbound-v04e","scale":0.75},{"id":"kb-2026"}]})");
        const auto parsed = parse_ninfer_overlays_json(body);
        if (!parsed || parsed->size() != 2 || (*parsed)[0].id != "unbound-v04e" ||
            std::fabs(*(*parsed)[0].scale - 0.75F) > 1e-6F || (*parsed)[1].id != "kb-2026" ||
            (*parsed)[1].scale.has_value()) {
            std::cerr << "FAIL: ninfer_overlays JSON parse mismatch\n";
            ++failures;
        }
        const auto r = resolve_model_and_overlays("Qwen4-35B-A3B", names, parsed);
        if (!r.explicit_overlays || r.explicit_overlays->size() != 2) {
            std::cerr << "FAIL: resolve with json_overlays mismatch\n";
            ++failures;
        }
        // Conflicting model suffix + ninfer_overlays must throw 400.
        bool threw_400 = false;
        try {
            (void)resolve_model_and_overlays("Qwen4-35B-A3B:unbound-v04e", names, parsed);
        } catch (const ApiException& ex) { threw_400 = (ex.error().status == 400); }
        if (!threw_400) {
            std::cerr << "FAIL: expected 400 on conflicting model suffix + ninfer_overlays\n";
            ++failures;
        }
    }
    // Empty ninfer_overlays: [] forces Stock.
    {
        const RequestJson body = RequestJson::parse(R"({"ninfer_overlays":[]})");
        const auto parsed      = parse_ninfer_overlays_json(body);
        if (!parsed.has_value() || !parsed->empty()) {
            std::cerr << "FAIL: empty ninfer_overlays array should be engaged empty\n";
            ++failures;
        }
    }
    // Unknown base model returns 404.
    {
        bool threw_404 = false;
        try {
            (void)resolve_model_and_overlays("OtherModel:v04e", names);
        } catch (const ApiException& ex) { threw_404 = (ex.error().status == 404); }
        if (!threw_404) {
            std::cerr << "FAIL: unknown base model should throw 404\n";
            ++failures;
        }
    }
    // Duplicate IDs and bad syntax throw 400.
    for (std::string_view bad : {"a+a", "a@", "a@nan", "a@inf", "stock+a", "a+", "+a", "a@1@2"}) {
        bool threw_400 = false;
        try {
            (void)parse_overlay_spec(bad);
        } catch (const ApiException& ex) { threw_400 = (ex.error().status == 400); }
        if (!threw_400) {
            std::cerr << "FAIL: expected 400 for bad overlay spec '" << bad << "'\n";
            ++failures;
        }
    }
    // Derive ID from path.
    if (derive_overlay_id_from_path(R"(C:\models\overlays\example-v04e.subspace.ninfer-overlay)") !=
            "example-v04e" ||
        derive_overlay_id_from_path("/tmp/briefing-2026-stage2.ple-engram.ninfer-overlay") !=
            "briefing-2026-stage2") {
        std::cerr << "FAIL: derive_overlay_id_from_path mismatch\n";
        ++failures;
    }
    // OverlayError status mapping.
    if (overlay_error_to_api_error(ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument, "a")).status != 400 ||
        overlay_error_to_api_error(ninfer::OverlayError(ninfer::OverlayErrorKind::NotFound, "b")).status != 404 ||
        overlay_error_to_api_error(ninfer::OverlayError(ninfer::OverlayErrorKind::Conflict, "c")).status != 409 ||
        overlay_error_to_api_error(ninfer::OverlayError(ninfer::OverlayErrorKind::Unsupported, "d")).status != 501) {
        std::cerr << "FAIL: overlay_error_to_api_error status mapping mismatch\n";
        ++failures;
    }
    return failures;
}

#if NINFER_ENABLE_QWEN4_EXP
int test_overlay_signature_and_parser() {
    using namespace ninfer::models::qwen4_exp;
    int failures = 0;

    // Empty and all-zero-scale components yield exact Stock signature {0, 0}.
    const std::array<std::uint8_t, 32> hash_a = {1, 2, 3, 4};
    const std::array<std::uint8_t, 32> hash_b = {9, 8, 7, 6};
    const auto sig_empty                      = compute_overlay_signature({});
    if (sig_empty[0] != 0 || sig_empty[1] != 0) {
        std::cerr << "FAIL: empty overlay signature must be {0,0}\n";
        ++failures;
    }
    const std::vector<SignatureComponent> zero_only = {
        {ninfer::OverlayKind::SubspaceV1, hash_a, 0}};
    const auto sig_zero = compute_overlay_signature(zero_only);
    if (sig_zero[0] != 0 || sig_zero[1] != 0) {
        std::cerr << "FAIL: scale=0 overlay signature must be {0,0}\n";
        ++failures;
    }

    // Order-invariant, sensitive to scale and hash.
    const std::vector<SignatureComponent> ab = {
        {ninfer::OverlayKind::SubspaceV1, hash_a, 10000},
        {ninfer::OverlayKind::PleEngramV1, hash_b, 10000}};
    const std::vector<SignatureComponent> ba = {
        {ninfer::OverlayKind::PleEngramV1, hash_b, 10000},
        {ninfer::OverlayKind::SubspaceV1, hash_a, 10000}};
    const std::vector<SignatureComponent> ab_scaled = {
        {ninfer::OverlayKind::SubspaceV1, hash_a, 5000},
        {ninfer::OverlayKind::PleEngramV1, hash_b, 10000}};
    const auto s_ab = compute_overlay_signature(ab);
    const auto s_ba = compute_overlay_signature(ba);
    const auto s_sc = compute_overlay_signature(ab_scaled);
    if (s_ab != s_ba || (s_ab[0] == 0 && s_ab[1] == 0) || s_ab == s_sc) {
        std::cerr << "FAIL: overlay signature invariance/sensitivity check failed\n";
        ++failures;
    }

    // Synthetic safetensors round-trip for subspace_v1 and clean Unsupported rejection for lora_v1.
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto write_st = [](const std::filesystem::path& p, const nlohmann::json& header,
                             const std::vector<std::uint8_t>& payload) {
        const std::string hdr = header.dump();
        const std::uint64_t n = hdr.size();
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        if (!payload.empty()) {
            f.write(reinterpret_cast<const char*>(payload.data()),
                    static_cast<std::streamsize>(payload.size()));
        }
    };

    const auto sub_path  = tmp_dir / "ninfer_test_subspace.ninfer-overlay";
    const auto lora_path = tmp_dir / "ninfer_test_lora.ninfer-overlay";
    {
        // H=8, R=2, L=2, E=4
        std::vector<float> q_row(8 * 2);
        for (int i = 0; i < 8; ++i) {
            q_row[i * 2 + 0] = static_cast<float>(i + 1);
            q_row[i * 2 + 1] = static_cast<float>(100 + i);
        }
        std::vector<float> w_attn = {0.5F, 0.25F};
        std::vector<float> w_sh   = {0.8F, 0.4F};
        std::vector<float> w_rt   = {0.6F, 0.3F};
        std::vector<std::uint8_t> mask = {1, 0, 1, 1};
        std::vector<std::uint8_t> blob;
        const auto append = [&](const void* ptr, std::size_t bytes) -> std::pair<std::size_t, std::size_t> {
            const std::size_t off = blob.size();
            blob.resize(off + bytes);
            std::memcpy(blob.data() + off, ptr, bytes);
            return {off, off + bytes};
        };
        const auto [q0, q1]   = append(q_row.data(), q_row.size() * 4);
        const auto [wa0, wa1] = append(w_attn.data(), w_attn.size() * 4);
        const auto [ws0, ws1] = append(w_sh.data(), w_sh.size() * 4);
        const auto [wr0, wr1] = append(w_rt.data(), w_rt.size() * 4);
        const auto [m0, m1]   = append(mask.data(), mask.size());

        nlohmann::json hdr = {
            {"__metadata__",
             {{"format", "ninfer_overlay_v1"},
              {"kind", "subspace_v1"},
              {"architecture", "qwen4_moe"},
              {"base_artifact_id", "0123456789abcdef0123456789abcdef"},
              {"default_scale", "0.9"},
              {"name", "test-subspace"}}},
            {"layers.1.Q", {{"dtype", "F32"}, {"shape", {8, 2}}, {"data_offsets", {q0, q1}}}},
            {"layers.1.w_attn", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {wa0, wa1}}}},
            {"layers.1.w_shared_mlp", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {ws0, ws1}}}},
            {"layers.1.w_routed_mlp", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {wr0, wr1}}}},
            {"layers.1.routed_expert_mask", {{"dtype", "U8"}, {"shape", {4}}, {"data_offsets", {m0, m1}}}},
        };
        write_st(sub_path, hdr, blob);

        const auto parsed = parse_overlay_file(sub_path.string(), 8, 2, 4,
                                               "0123456789abcdef0123456789abcdef");
        if (parsed.kind != ninfer::OverlayKind::SubspaceV1 || parsed.subspace_layers.size() != 1 ||
            parsed.subspace_layers[0].layer != 1 || parsed.subspace_layers[0].rank != 2 ||
            !parsed.has_routed_expert_mask || std::fabs(parsed.default_scale - 0.9F) > 1e-6F ||
            // Verify Q was transposed to column-major Q_col[k * H + i]:
            parsed.subspace_layers[0].q_cols[0 * 8 + 3] != 4.0F ||
            parsed.subspace_layers[0].q_cols[1 * 8 + 3] != 103.0F) {
            std::cerr << "FAIL: synthetic subspace_v1 parse/transpose mismatch\n";
            ++failures;
        }
        // Mismatched base_artifact_id must fail cleanly.
        bool rejected_id = false;
        try {
            (void)parse_overlay_file(sub_path.string(), 8, 2, 4,
                                     "ffffffffffffffffffffffffffffffff");
        } catch (const ninfer::OverlayError& ex) {
            rejected_id = (ex.kind() == ninfer::OverlayErrorKind::InvalidArgument);
        }
        if (!rejected_id) {
            std::cerr << "FAIL: mismatched base_artifact_id should throw InvalidArgument\n";
            ++failures;
        }
    }
    {
        // Phase 3a dense residual lora_v1 round-trip: BF16 attn_in_out + F32 mlp_in_out with bias,
        // spec_json activation="relu" and norm_input=true, and lora_B [H, r] -> [r, H] transpose.
        auto f32_to_bf16_u16 = [](float v) -> std::uint16_t {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            return static_cast<std::uint16_t>(bits >> 16U);
        };
        std::vector<std::uint16_t> a_attn_bf16(2 * 8);
        std::vector<std::uint16_t> b_attn_bf16(8 * 2);
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < 8; ++i) {
                a_attn_bf16[k * 8 + i] = f32_to_bf16_u16(static_cast<float>((k + 1) * 2 + i));
                b_attn_bf16[i * 2 + k] = f32_to_bf16_u16(static_cast<float>(50 * (k + 1) + i));
            }
        }
        std::vector<float> a_mlp_f32(3 * 8);
        std::vector<float> b_mlp_f32(8 * 3);
        std::vector<float> bias_mlp = {-0.5F, 0.25F, 1.5F};
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < 8; ++i) {
                a_mlp_f32[k * 8 + i] = static_cast<float>(k + 0.125F * i);
                b_mlp_f32[i * 3 + k] = static_cast<float>(100 * k + i);
            }
        }
        std::vector<std::uint8_t> blob;
        const auto append = [&](const void* ptr,
                                std::size_t bytes) -> std::pair<std::size_t, std::size_t> {
            const std::size_t off = blob.size();
            blob.resize(off + bytes);
            std::memcpy(blob.data() + off, ptr, bytes);
            return {off, off + bytes};
        };
        const auto [aa0, aa1] = append(a_attn_bf16.data(), a_attn_bf16.size() * 2);
        const auto [ba0, ba1] = append(b_attn_bf16.data(), b_attn_bf16.size() * 2);
        const auto [am0, am1] = append(a_mlp_f32.data(), a_mlp_f32.size() * 4);
        const auto [bm0, bm1] = append(b_mlp_f32.data(), b_mlp_f32.size() * 4);
        const auto [bi0, bi1] = append(bias_mlp.data(), bias_mlp.size() * 4);

        nlohmann::json hdr = {
            {"__metadata__",
             {{"format", "ninfer_overlay_v1"},
              {"kind", "lora_v1"},
              {"architecture", "qwen4_moe"},
              {"base_artifact_id", "0123456789abcdef0123456789abcdef"},
              {"default_scale", "0.75"},
              {"spec_json", R"({"activation":"relu","norm_input":true})"},
              {"name", "test-phase3a-lora"}}},
            {"layers.1.attn_in_out.lora_A",
             {{"dtype", "BF16"}, {"shape", {2, 8}}, {"data_offsets", {aa0, aa1}}}},
            {"layers.1.attn_in_out.lora_B",
             {{"dtype", "BF16"}, {"shape", {8, 2}}, {"data_offsets", {ba0, ba1}}}},
            {"layers.1.mlp_in_out.lora_A",
             {{"dtype", "F32"}, {"shape", {3, 8}}, {"data_offsets", {am0, am1}}}},
            {"layers.1.mlp_in_out.lora_B",
             {{"dtype", "F32"}, {"shape", {8, 3}}, {"data_offsets", {bm0, bm1}}}},
            {"layers.1.mlp_in_out.lora_bias",
             {{"dtype", "F32"}, {"shape", {3}}, {"data_offsets", {bi0, bi1}}}},
        };
        write_st(lora_path, hdr, blob);
        const auto parsed = parse_overlay_file(lora_path.string(), 8, 2, 4,
                                               "0123456789abcdef0123456789abcdef");
        if (parsed.kind != ninfer::OverlayKind::LoraV1 || parsed.lora_layers.size() != 1 ||
            parsed.lora_layers[0].layer != 1 || parsed.max_rank != 3 ||
            std::fabs(parsed.default_scale - 0.75F) > 1e-6F ||
            !parsed.lora_layers[0].attn_in_out || !parsed.lora_layers[0].mlp_in_out ||
            parsed.lora_layers[0].attn_in_out->rank != 2 ||
            parsed.lora_layers[0].attn_in_out->activation != ninfer::ops::LoraActivation::Relu ||
            !parsed.lora_layers[0].attn_in_out->norm_input ||
            parsed.lora_layers[0].attn_in_out->b_cols[1 * 8 + 5] != 105.0F ||
            parsed.lora_layers[0].mlp_in_out->rank != 3 ||
            parsed.lora_layers[0].mlp_in_out->bias.size() != 3 ||
            parsed.lora_layers[0].mlp_in_out->bias[2] != 1.5F ||
            parsed.lora_layers[0].mlp_in_out->b_cols[2 * 8 + 6] != 206.0F) {
            std::cerr << "FAIL: synthetic Phase 3a lora_v1 parse/transpose mismatch\n";
            ++failures;
        }

        // Phase 3b per-projection & sparse-expert MoE lora_v1 round-trip
        // (H=8, attn_in=16, shared/routed inter=4, E=4, E_sel=2, r=2).
        std::vector<std::uint8_t> p3b_blob;
        const auto append_p3b = [&](const void* ptr,
                                    std::size_t bytes) -> std::pair<std::size_t, std::size_t> {
            const std::size_t off = p3b_blob.size();
            p3b_blob.resize(off + bytes);
            std::memcpy(p3b_blob.data() + off, ptr, bytes);
            return {off, off + bytes};
        };
        std::vector<std::uint16_t> ao_a(2 * 16), ao_b(8 * 2);
        std::vector<float> ao_norm(8, 1.02F);
        std::vector<std::uint16_t> sh_a(2 * 4), sh_b(8 * 2);
        std::vector<float> sh_norm(8, 0.98F);
        std::vector<std::uint32_t> rt_idx = {1U, 3U};
        std::vector<std::uint16_t> rt_a(2 * 2 * 4), rt_b(8 * 2);
        for (std::size_t i = 0; i < ao_a.size(); ++i) ao_a[i] = f32_to_bf16_u16(0.5F);
        for (int i = 0; i < 8; ++i) {
            ao_b[i * 2 + 0] = f32_to_bf16_u16(static_cast<float>(i + 1));
            ao_b[i * 2 + 1] = f32_to_bf16_u16(static_cast<float>(50 + i));
            sh_b[i * 2 + 0] = f32_to_bf16_u16(static_cast<float>(10 + i));
            sh_b[i * 2 + 1] = f32_to_bf16_u16(static_cast<float>(60 + i));
            rt_b[i * 2 + 0] = f32_to_bf16_u16(static_cast<float>(20 + i));
            rt_b[i * 2 + 1] = f32_to_bf16_u16(static_cast<float>(70 + i));
        }
        for (std::size_t i = 0; i < sh_a.size(); ++i) sh_a[i] = f32_to_bf16_u16(0.25F);
        for (std::size_t i = 0; i < rt_a.size(); ++i) rt_a[i] = f32_to_bf16_u16(0.125F * float(i % 4 + 1));
        const auto [aoa0, aoa1] = append_p3b(ao_a.data(), ao_a.size() * 2);
        const auto [aob0, aob1] = append_p3b(ao_b.data(), ao_b.size() * 2);
        const auto [aon0, aon1] = append_p3b(ao_norm.data(), ao_norm.size() * 4);
        const auto [sha0, sha1] = append_p3b(sh_a.data(), sh_a.size() * 2);
        const auto [shb0, shb1] = append_p3b(sh_b.data(), sh_b.size() * 2);
        const auto [shn0, shn1] = append_p3b(sh_norm.data(), sh_norm.size() * 4);
        const auto [rti0, rti1] = append_p3b(rt_idx.data(), rt_idx.size() * 4);
        const auto [rta0, rta1] = append_p3b(rt_a.data(), rt_a.size() * 2);
        const auto [rtb0, rtb1] = append_p3b(rt_b.data(), rt_b.size() * 2);
        nlohmann::json p3b_hdr  = {
            {"__metadata__",
             {{"format", "ninfer_overlay_v1"},
              {"kind", "lora_v1"},
              {"name", "test-lora-p3b"},
              {"architecture", "qwen4_moe"},
              {"base_artifact_id", "0123456789abcdef0123456789abcdef"},
              {"default_scale", "1.0"},
              {"spec_json", R"({"dtype":"bf16","moe_layout":"shared_b_sparse_experts"})"}}},
            {"layers.0.attn_out.lora_A",
             {{"dtype", "BF16"}, {"shape", {2, 16}}, {"data_offsets", {aoa0, aoa1}}}},
            {"layers.0.attn_out.lora_B",
             {{"dtype", "BF16"}, {"shape", {8, 2}}, {"data_offsets", {aob0, aob1}}}},
            {"layers.0.attn_out.row_norm_scale",
             {{"dtype", "F32"}, {"shape", {8}}, {"data_offsets", {aon0, aon1}}}},
            {"layers.0.shared_mlp_down.lora_A",
             {{"dtype", "BF16"}, {"shape", {2, 4}}, {"data_offsets", {sha0, sha1}}}},
            {"layers.0.shared_mlp_down.lora_B",
             {{"dtype", "BF16"}, {"shape", {8, 2}}, {"data_offsets", {shb0, shb1}}}},
            {"layers.0.shared_mlp_down.row_norm_scale",
             {{"dtype", "F32"}, {"shape", {8}}, {"data_offsets", {shn0, shn1}}}},
            {"layers.0.routed_mlp_down.expert_indices",
             {{"dtype", "U32"}, {"shape", {2}}, {"data_offsets", {rti0, rti1}}}},
            {"layers.0.routed_mlp_down.lora_A",
             {{"dtype", "BF16"}, {"shape", {2, 2, 4}}, {"data_offsets", {rta0, rta1}}}},
            {"layers.0.routed_mlp_down.lora_B_shared",
             {{"dtype", "BF16"}, {"shape", {8, 2}}, {"data_offsets", {rtb0, rtb1}}}},
        };
        write_st(lora_path, p3b_hdr, p3b_blob);
        const auto p3b = parse_overlay_file(lora_path.string(), 8, 2, 4,
                                            "0123456789abcdef0123456789abcdef");
        if (p3b.kind != ninfer::OverlayKind::LoraV1 || p3b.lora_layers.size() != 1 ||
            !p3b.has_row_norm_scales || !p3b.has_routed_expert_mask ||
            !p3b.lora_layers[0].attn_out || p3b.lora_layers[0].attn_out->in_dim != 16 ||
            p3b.lora_layers[0].attn_out->b_cols[1 * 8 + 3] != 53.0F ||
            p3b.lora_layers[0].attn_out->row_norm_scale.size() != 8 ||
            !p3b.lora_layers[0].shared_mlp_down ||
            p3b.lora_layers[0].shared_mlp_down->in_dim != 4 ||
            !p3b.lora_layers[0].routed_mlp_down ||
            p3b.lora_layers[0].routed_mlp_down->num_selected != 2 ||
            p3b.lora_layers[0].routed_mlp_down->expert_to_slot !=
                std::vector<std::int16_t>{-1, 0, -1, 1} ||
            p3b.lora_layers[0].routed_mlp_down->b_shared_cols[1 * 8 + 4] != 74.0F) {
            std::cerr << "FAIL: synthetic Phase 3b lora_v1 parse/LUT/transpose mismatch\n";
            ++failures;
        }

        // Duplicate or out-of-range expert_indices must throw InvalidArgument.
        std::vector<std::uint32_t> bad_idx = {1U, 1U};
        std::vector<std::uint8_t> bad_p3b  = p3b_blob;
        std::memcpy(bad_p3b.data() + rti0, bad_idx.data(), bad_idx.size() * 4);
        write_st(lora_path, p3b_hdr, bad_p3b);
        bool rejected_dup_expert = false;
        try {
            (void)parse_overlay_file(lora_path.string(), 8, 2, 4,
                                     "0123456789abcdef0123456789abcdef");
        } catch (const ninfer::OverlayError& ex) {
            rejected_dup_expert = (ex.kind() == ninfer::OverlayErrorKind::InvalidArgument);
        }
        if (!rejected_dup_expert) {
            std::cerr << "FAIL: duplicate routed expert_indices should throw InvalidArgument\n";
            ++failures;
        }

        // Truly unsupported lora_v1 targets (e.g. qkv_proj) must still return 501 Unsupported.
        std::vector<float> dummy_row(8, 1.0F);
        std::vector<std::uint8_t> legacy_blob(8 * 4);
        std::memcpy(legacy_blob.data(), dummy_row.data(), legacy_blob.size());
        nlohmann::json legacy_hdr = {
            {"__metadata__",
             {{"format", "ninfer_overlay_v1"},
              {"kind", "lora_v1"},
              {"architecture", "qwen4_moe"},
              {"base_artifact_id", "0123456789abcdef0123456789abcdef"}}},
            {"layers.0.qkv_proj.lora_A",
             {{"dtype", "F32"}, {"shape", {1, 8}}, {"data_offsets", {0, 32}}}},
        };
        write_st(lora_path, legacy_hdr, legacy_blob);
        bool rejected_unsupported = false;
        try {
            (void)parse_overlay_file(lora_path.string(), 8, 2, 4,
                                     "0123456789abcdef0123456789abcdef");
        } catch (const ninfer::OverlayError& ex) {
            rejected_unsupported = (ex.kind() == ninfer::OverlayErrorKind::Unsupported);
        }
        if (!rejected_unsupported) {
            std::cerr << "FAIL: unknown lora_v1 target should throw Unsupported\n";
            ++failures;
        }

        // Invalid spec_json activation must throw InvalidArgument.
        nlohmann::json bad_act_hdr = hdr;
        bad_act_hdr["__metadata__"]["spec_json"] = R"({"activation":"gelu"})";
        write_st(lora_path, bad_act_hdr, blob);
        bool rejected_bad_act = false;
        try {
            (void)parse_overlay_file(lora_path.string(), 8, 2, 4,
                                     "0123456789abcdef0123456789abcdef");
        } catch (const ninfer::OverlayError& ex) {
            rejected_bad_act = (ex.kind() == ninfer::OverlayErrorKind::InvalidArgument);
        }
        if (!rejected_bad_act) {
            std::cerr << "FAIL: invalid lora_v1 activation should throw InvalidArgument\n";
            ++failures;
        }
    }
    std::error_code ec;
    std::filesystem::remove(sub_path, ec);
    std::filesystem::remove(lora_path, ec);
    return failures;
}
#endif

int test_models_list_overlay_aliases() {
    int failures = 0;
    ninfer::OverlaySlotInfo s1;
    s1.id = "v04e";
    ninfer::OverlaySlotInfo s2;
    s2.id = "kb_v2";
    const std::vector<ninfer::OverlaySlotInfo> loaded{s1, s2};

    const auto no_default = overlay_model_alias_ids("Qwen4-35B-A3B", loaded, false);
    if (no_default != std::vector<std::string>{"Qwen4-35B-A3B:v04e", "Qwen4-35B-A3B:kb_v2"}) {
        std::cerr << "FAIL: /v1/models aliases without default_overlays mismatch\n";
        ++failures;
    }
    const auto with_default = overlay_model_alias_ids("Qwen4-35B-A3B", loaded, true);
    if (with_default !=
        std::vector<std::string>{"Qwen4-35B-A3B:stock", "Qwen4-35B-A3B:v04e",
                                 "Qwen4-35B-A3B:kb_v2"}) {
        std::cerr << "FAIL: /v1/models aliases with default_overlays must expose :stock first\n";
        ++failures;
    }
    const auto empty_no_default = overlay_model_alias_ids("Qwen4-35B-A3B", {}, false);
    if (!empty_no_default.empty()) {
        std::cerr << "FAIL: empty overlays without default must emit no extra aliases\n";
        ++failures;
    }
    const auto empty_with_default = overlay_model_alias_ids("Qwen4-35B-A3B", {}, true);
    if (empty_with_default != std::vector<std::string>{"Qwen4-35B-A3B:stock"}) {
        std::cerr << "FAIL: empty overlays with default must still expose :stock\n";
        ++failures;
    }
    return failures;
}

int test_kb_cartridge_v1() {
    int failures       = 0;
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto write_kb = [](const std::filesystem::path& p, const nlohmann::json& meta,
                             const std::string& manifest_str,
                             const std::string& tensor_dtype = "U8") {
        nlohmann::json hdr = {
            {"__metadata__", meta},
            {"kb.manifest_json",
             {{"dtype", tensor_dtype},
              {"shape", {manifest_str.size()}},
              {"data_offsets", {0, manifest_str.size()}}}},
        };
        const std::string hdr_str = hdr.dump();
        const std::uint64_t n     = hdr_str.size();
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
        f.write(manifest_str.data(), static_cast<std::streamsize>(manifest_str.size()));
    };

    const auto vexor_path  = tmp_dir / "ninfer_test_vexordb.kb.ninfer-overlay";
    const auto botany_path = tmp_dir / "ninfer_test_botany.kb-cartridge.ninfer-overlay";
    const auto always_path = tmp_dir / "ninfer_test_always.kb.ninfer-overlay";
    const auto bad_path    = tmp_dir / "ninfer_test_bad_kb.ninfer-overlay";

    const nlohmann::json vexor_manifest = {
        {"avg_doc_len", 48.5},
        {"idf", {{"vexordb", 2.8}, {"grpc", 2.1}, {"9184", 3.0}, {"wal-z4", 3.2}, {"crc32c", 2.9}}},
        {"chunks",
         {{{"id", 0},
           {"title", "VexorDB v4.2 Technical Reference"},
           {"source", "kb_vexordb_api.md"},
           {"text", "VexorDB v4.2 listens on gRPC port 9184 using WAL-Z4 with CRC32C checksums."},
           {"entities", {"vexordb", "vexordb v4.2", "wal-z4", "raft-lite", "vql"}},
           {"terms", {{"vexordb", 2}, {"grpc", 1}, {"9184", 1}, {"wal-z4", 1}, {"crc32c", 1}}},
           {"doc_len", 45}}}},
    };
    const nlohmann::json botany_manifest = {
        {"avg_doc_len", 30.0},
        {"idf", {{"solanum", 1.2}, {"cryophyla", 4.0}, {"glacier", 2.5}, {"blue", 1.8}}},
        {"chunks",
         {{{"id", 0},
           {"title", "Solanum Cryophyla Field Notes"},
           {"source", "botany.md"},
           {"text", "Solanum Cryophyla is a fictional alpine nightshade thriving at -18C."},
           {"entities", {"solanum cryophyla"}},
           {"terms", {{"solanum", 1}, {"cryophyla", 1}, {"alpine", 1}, {"nightshade", 1}}},
           {"doc_len", 28}}}},
    };
    const nlohmann::json always_manifest = {
        {"avg_doc_len", 10.0},
        {"idf", {{"alpha", 1.5}}},
        {"chunks",
         {{{"id", 0},
           {"title", "Pinned Briefing"},
           {"source", "brief.md"},
           {"text", "Codename Aurora launches Tuesday at 09:00 UTC."},
           {"entities", {"codename aurora"}},
           {"terms", {{"aurora", 1}, {"tuesday", 1}}},
           {"doc_len", 8}}}},
    };

    write_kb(vexor_path,
             {{"format", "ninfer_overlay_v1"},
              {"kind", "kb_cartridge_v1"},
              {"name", "vexordb-kb"},
              {"architecture", "any"},
              {"default_scale", "1.0"},
              {"spec_json",
               R"({"version":1,"top_k":3,"max_inject_chars":4000,"min_score":2.0,"min_term_hits":2,"always_inject_if_chars_le":0,"num_chunks":1})"}},
             vexor_manifest.dump());
    write_kb(botany_path,
             {{"format", "ninfer_overlay_v1"},
              {"kind", "kb_cartridge_v1"},
              {"name", "botany-kb"},
              {"architecture", "any"},
              {"default_scale", "1.0"},
              {"spec_json", R"({"version":1,"top_k":3,"min_score":2.0,"min_term_hits":2,"num_chunks":1})"}},
             botany_manifest.dump());
    write_kb(always_path,
             {{"format", "ninfer_overlay_v1"},
              {"kind", "kb_cartridge_v1"},
              {"name", "always-kb"},
              {"architecture", "any"},
              {"default_scale", "1.0"},
              {"spec_json", R"({"version":1,"always_inject_if_chars_le":512,"num_chunks":1})"}},
             always_manifest.dump());

    const auto peeked = peek_overlay_kind_from_file(vexor_path.string());
    if (!peeked || *peeked != "kb_cartridge_v1") {
        std::cerr << "FAIL: peek_overlay_kind_from_file failed for kb_cartridge_v1\n";
        ++failures;
    }
    if (derive_overlay_id_from_path(vexor_path.string()) != "ninfer_test_vexordb" ||
        derive_overlay_id_from_path(botany_path.string()) != "ninfer_test_botany") {
        std::cerr << "FAIL: derive_overlay_id_from_path did not strip .kb / .kb-cartridge\n";
        ++failures;
    }

    KbCartridgeStore store;
    const auto v_info = store.load("vexordb_kb", vexor_path.string());
    const auto b_info = store.load("botany_kb", botany_path.string());
    const auto a_info = store.load("always_kb", always_path.string());
    if (v_info.kind != ninfer::OverlayKind::KbCartridgeV1 || v_info.vram_bytes != 0 ||
        v_info.layer_count != 0 || v_info.row_count != 1 || v_info.sha256.size() != 64 ||
        b_info.row_count != 1 || a_info.row_count != 1) {
        std::cerr << "FAIL: kb_cartridge_v1 loaded OverlaySlotInfo mismatch\n";
        ++failures;
    }

    // Multi-cartridge + subspace_v1 composition
    const auto spec_bindings = parse_overlay_spec("v04e+vexordb_kb+botany_kb@0.5");
    std::vector<KbCartridgeBinding> kb_out;
    std::vector<ninfer::OverlayRequestBinding> gpu_out;
    store.partition_bindings(spec_bindings, kb_out, gpu_out);
    if (kb_out.size() != 2 || gpu_out.size() != 1 || gpu_out[0].id != "v04e" ||
        kb_out[0].cartridge->info.id != "vexordb_kb" || kb_out[0].scale != 1.0F ||
        kb_out[1].cartridge->info.id != "botany_kb" || std::fabs(kb_out[1].scale - 0.5F) > 1e-6F) {
        std::cerr << "FAIL: multi-cartridge + subspace_v1 partition_bindings mismatch\n";
        ++failures;
    }

    const auto make_turn = [](ninfer::ChatRole role, std::string text) {
        ChatTurn t;
        t.role = role;
        ContentPart p;
        p.kind     = ContentKind::Text;
        p.type_raw = "text";
        p.text     = std::move(text);
        t.content.push_back(std::move(p));
        return t;
    };

    // Exact entity match injects B_user_prefix while leaving system turn untouched
    {
        std::vector<ChatTurn> msgs{
            make_turn(ninfer::ChatRole::System, "You are a helpful assistant."),
            make_turn(ninfer::ChatRole::User, "What port does VexorDB v4.2 use?"),
        };
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, kb_out);
        if (stats.matched_chunks != 1 || stats.top_score < 20.0 || stats.injected_chars == 0 ||
            msgs[0].content[0].text != "You are a helpful assistant." ||
            msgs[1].content[0].text.find("[Established Knowledge") != 0 ||
            msgs[1].content[0].text.find("9184") == std::string::npos ||
            msgs[1].content[0].text.find("What port does VexorDB v4.2 use?") == std::string::npos) {
            std::cerr << "FAIL: VexorDB v4.2 entity match injection failed\n";
            ++failures;
        }
    }

    // Close-cousin rejection: Solanum tuberosum MUST NOT trigger Solanum Cryophyla;
    // InfluxDB MUST NOT trigger VexorDB; substring "myvexordb" MUST NOT match "vexordb"
    for (const char* q :
         {"Tell me about Solanum tuberosum.", "How does InfluxDB store time series?",
          "Does myvexordb work on ARM?"}) {
        std::vector<ChatTurn> msgs{make_turn(ninfer::ChatRole::User, q)};
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, kb_out);
        if (stats.matched_chunks != 0 || stats.injected_chars != 0 ||
            msgs[0].content[0].text != q) {
            std::cerr << "FAIL: close-cousin query triggered false positive: " << q << "\n";
            ++failures;
        }
    }

    // Positive check for Solanum Cryophyla
    {
        std::vector<ChatTurn> msgs{
            make_turn(ninfer::ChatRole::User, "Describe Solanum Cryophyla habitat.")};
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, kb_out);
        if (stats.matched_chunks != 1 ||
            msgs[0].content[0].text.find("-18C") == std::string::npos) {
            std::cerr << "FAIL: Solanum Cryophyla positive match failed\n";
            ++failures;
        }
    }

    // Multi-turn <80-char follow-up query window concatenates previous user turn
    {
        std::vector<ChatTurn> msgs{
            make_turn(ninfer::ChatRole::User, "We are evaluating VexorDB v4.2 for storage."),
            make_turn(ninfer::ChatRole::Assistant, "What would you like to know?"),
            make_turn(ninfer::ChatRole::User, "what port does it use?"),
        };
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, kb_out);
        if (stats.matched_chunks != 1 ||
            msgs[0].content[0].text != "We are evaluating VexorDB v4.2 for storage." ||
            msgs[2].content[0].text.find("9184") == std::string::npos ||
            msgs[2].content[0].text.find("what port does it use?") == std::string::npos) {
            std::cerr << "FAIL: multi-turn short follow-up retrieval failed\n";
            ++failures;
        }
    }

    // scale=0.0f disables cartridge completely (bit-exact Stock)
    {
        std::vector<KbCartridgeBinding> zero_bindings = kb_out;
        for (auto& b : zero_bindings) b.scale = 0.0F;
        std::vector<ChatTurn> msgs{
            make_turn(ninfer::ChatRole::User, "What port does VexorDB v4.2 use?")};
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, zero_bindings);
        if (stats.matched_chunks != 0 || stats.injected_chars != 0 ||
            msgs[0].content[0].text != "What port does VexorDB v4.2 use?") {
            std::cerr << "FAIL: scale=0.0 kb_cartridge_v1 did not behave as exact no-op\n";
            ++failures;
        }
    }

    // Multimodal user message array injection preserves image parts and prepends to first text
    {
        ChatTurn mm;
        mm.role = ninfer::ChatRole::User;
        ContentPart img;
        img.kind     = ContentKind::Image;
        img.type_raw = "image_url";
        mm.content.push_back(img);
        ContentPart txt;
        txt.kind     = ContentKind::Text;
        txt.type_raw = "text";
        txt.text     = "Check the WAL-Z4 config in this screenshot.";
        mm.content.push_back(txt);
        std::vector<ChatTurn> msgs{mm};
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, kb_out);
        if (stats.matched_chunks != 1 || msgs[0].content.size() != 2 ||
            msgs[0].content[0].kind != ContentKind::Image ||
            msgs[0].content[1].kind != ContentKind::Text ||
            msgs[0].content[1].text.find("[Established Knowledge") != 0 ||
            msgs[0].content[1].text.find("Check the WAL-Z4 config") == std::string::npos) {
            std::cerr << "FAIL: multimodal user array injection failed\n";
            ++failures;
        }
    }

    // always_inject_if_chars_le injects small cartridge on unrelated prompt
    {
        std::vector<KbCartridgeBinding> always_kb;
        std::vector<ninfer::OverlayRequestBinding> gpu_none;
        store.partition_bindings(parse_overlay_spec("always_kb"), always_kb, gpu_none);
        std::vector<ChatTurn> msgs{make_turn(ninfer::ChatRole::User, "Hello world!")};
        const auto stats = retrieve_and_inject_kb_cartridges(msgs, always_kb);
        if (stats.matched_chunks != 1 || !gpu_none.empty() ||
            msgs[0].content[0].text.find("Codename Aurora") == std::string::npos) {
            std::cerr << "FAIL: always_inject_if_chars_le did not inject\n";
            ++failures;
        }
    }

    // Validation errors: bad version throws InvalidArgument
    write_kb(bad_path,
             {{"format", "ninfer_overlay_v1"},
              {"kind", "kb_cartridge_v1"},
              {"spec_json", R"({"version":2})"}},
             vexor_manifest.dump());
    bool rejected_bad_ver = false;
    try {
        (void)parse_kb_cartridge_file(bad_path.string());
    } catch (const ninfer::OverlayError& ex) {
        rejected_bad_ver = (ex.kind() == ninfer::OverlayErrorKind::InvalidArgument);
    }
    if (!rejected_bad_ver) {
        std::cerr << "FAIL: invalid kb_cartridge_v1 version should throw InvalidArgument\n";
        ++failures;
    }

    store.unload("vexordb_kb");
    if (store.contains("vexordb_kb") || store.list().size() != 2) {
        std::cerr << "FAIL: KbCartridgeStore::unload failed\n";
        ++failures;
    }

    std::error_code ec;
    std::filesystem::remove(vexor_path, ec);
    std::filesystem::remove(botany_path, ec);
    std::filesystem::remove(always_path, ec);
    std::filesystem::remove(bad_path, ec);
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_loopback();
    failures += test_parse_valid();
    failures += test_parse_invalid();
    failures += test_model_alias_and_spec_routing();
#if NINFER_ENABLE_QWEN4_EXP
    failures += test_overlay_signature_and_parser();
#endif
    failures += test_models_list_overlay_aliases();
    failures += test_kb_cartridge_v1();
    if (failures != 0) {
        std::cerr << "ninfer_http_overlays_test FAILED (" << failures << ")\n";
        return 1;
    }
    std::cout << "ninfer_http_overlays_test PASSED\n";
    return 0;
}

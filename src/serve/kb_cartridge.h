#pragma once

#include "ninfer/types.h"
#include "serve/request.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::serve {

struct KbCartridgeSpec {
    std::uint32_t version                = 1;
    std::uint32_t top_k                  = 3;    // clamped [1, 16]
    std::size_t max_inject_chars         = 4000; // clamped [256, 32768]
    double min_score                     = 2.0;
    std::uint32_t min_term_hits          = 2;
    std::size_t always_inject_if_chars_le = 0;   // 0 = strictly retrieve-gated
};

struct KbEntity {
    std::string lower;
    std::uint32_t word_count = 1;
};

struct KbChunk {
    std::uint32_t id = 0;
    std::string title;
    std::string source;
    std::string text;
    std::vector<KbEntity> entities;
    std::unordered_map<std::string, double> terms;
    double doc_len = 1.0;
};

struct ParsedKbCartridge {
    ninfer::OverlaySlotInfo info;
    KbCartridgeSpec spec;
    double avg_doc_len      = 1.0;
    std::size_t total_chars = 0;
    std::unordered_map<std::string, double> idf;
    std::vector<KbChunk> chunks;
};

struct KbCartridgeBinding {
    std::shared_ptr<const ParsedKbCartridge> cartridge;
    float scale = 1.0F;
};

// Reads ONLY the safetensors JSON header (never tensor payloads) and returns `__metadata__.kind`
// if present. Returns std::nullopt if the file cannot be opened or is not a valid safetensors
// overlay header (letting the regular loader report exact diagnostics).
[[nodiscard]] std::optional<std::string> peek_overlay_kind_from_file(const std::string& path);

// Parses and validates a `.ninfer-overlay` file with `format = "ninfer_overlay_v1"` and
// `kind = "kb_cartridge_v1"`. Architecture-agnostic (0 GPU VRAM).
// Throws ninfer::OverlayError(NotFound | InvalidArgument) on errors.
[[nodiscard]] ParsedKbCartridge parse_kb_cartridge_file(const std::string& path);

// Tokenizer exposed for unit testing: lowercase ASCII spans of [a-z0-9._-] with leading/trailing
// punctuation stripped, deduplicated, filtering built-in English stopwords.
[[nodiscard]] std::vector<std::string> tokenize_kb_query(std::string_view query_lower);

// Deterministic pure-C++ retrieval and prefix-cache-safe `B_user_prefix` injection across one or
// more bound `kb_cartridge_v1` cartridges. Leaves `messages` 100% untouched when 0 chunks qualify
// or all bindings have `scale <= 0`.
[[nodiscard]] KbCartridgeStats
retrieve_and_inject_kb_cartridges(std::vector<ChatTurn>& messages,
                                  std::span<const KbCartridgeBinding> bindings);

// Thread-safe host-CPU registry for mounted `kb_cartridge_v1` overlays (0 GPU VRAM).
class KbCartridgeStore {
public:
    KbCartridgeStore() = default;

    [[nodiscard]] ninfer::OverlaySlotInfo load(std::string_view id, const std::string& path);
    void unload(std::string_view id);
    [[nodiscard]] bool contains(std::string_view id) const;
    [[nodiscard]] std::vector<ninfer::OverlaySlotInfo> list() const;

    // Resolves any bindings matching loaded cartridges into `kb_out`, leaving non-KB bindings
    // untouched in `gpu_out` (in original order). Validates finite scales for KB bindings.
    void partition_bindings(std::span<const ninfer::OverlayRequestBinding> requested,
                            std::vector<KbCartridgeBinding>& kb_out,
                            std::vector<ninfer::OverlayRequestBinding>& gpu_out) const;

private:
    mutable std::mutex mutex_;
    std::map<std::string, std::shared_ptr<const ParsedKbCartridge>, std::less<>> entries_;
    std::vector<bool> used_slots_;
};

} // namespace ninfer::serve

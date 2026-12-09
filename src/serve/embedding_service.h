#pragma once

// Product-side residency-managed adapter for EnginePurpose::Embedding serving.

#include "ninfer/engine.h"
#include "product/config/options.h"
#include "serve/request.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace ninfer::serve {

// Inspects only the v3 .ninfer JSON directory (never tensor payloads) to auto-select
// EnginePurpose::Embedding for embedding architectures such as GemmaEmbedding2.
// Non-embedding or unreadable files fall back to EnginePurpose::Generation so Engine
// construction remains the authority for artifact validation errors.
[[nodiscard]] inline EnginePurpose
detect_artifact_purpose(const std::filesystem::path& artifact_path) {
    try {
        std::ifstream in(artifact_path, std::ios::binary);
        unsigned char header[32]{};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        static constexpr char kV3Magic[8] = {'N', 'I', 'N', 'F', 'E', 'R', '\0', '\3'};
        if (!in || std::memcmp(header, kV3Magic, sizeof(kV3Magic)) != 0) {
            return EnginePurpose::Generation;
        }
        std::uint64_t dir_size = 0;
        for (unsigned i = 0; i < 8; ++i) {
            dir_size |= static_cast<std::uint64_t>(header[8 + i]) << (8U * i);
        }
        if (dir_size == 0 || dir_size > 64ULL * 1024ULL * 1024ULL) {
            return EnginePurpose::Generation;
        }
        std::string directory(static_cast<std::size_t>(dir_size), '\0');
        in.read(directory.data(), static_cast<std::streamsize>(dir_size));
        if (!in) { return EnginePurpose::Generation; }
        const auto json = nlohmann::json::parse(directory);
        if (!json.is_object() || !json.contains("components") ||
            !json.at("components").is_object()) {
            return EnginePurpose::Generation;
        }
        const auto& components = json.at("components");
        if (!components.contains("text") || !components.at("text").is_object()) {
            return EnginePurpose::Generation;
        }
        const auto& text = components.at("text");
        if (!text.contains("config") || !text.at("config").is_object()) {
            return EnginePurpose::Generation;
        }
        const auto& cfg = text.at("config");
        if (cfg.contains("architectures") && cfg.at("architectures").is_array()) {
            for (const auto& arch : cfg.at("architectures")) {
                if (arch.is_string() && arch.get_ref<const std::string&>() == "GemmaEmbedding2") {
                    return EnginePurpose::Embedding;
                }
            }
        }
        if (cfg.contains("model_type") && cfg.at("model_type").is_string() &&
            cfg.at("model_type").get_ref<const std::string&>() == "gemma_embedding2") {
            return EnginePurpose::Embedding;
        }
    } catch (const std::exception&) {}
    return EnginePurpose::Generation;
}

class EmbeddingService {
public:
    explicit EmbeddingService(product::ServeOptions options,
                              StartupObserver startup_observer = {});

    [[nodiscard]] const product::ServeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ninfer::EngineOptions& engine_options() const { return engine_->options(); }
    [[nodiscard]] ninfer::EnginePurpose purpose() const { return engine_->purpose(); }
    [[nodiscard]] const EngineDescription& description() const { return engine_->description(); }
    [[nodiscard]] const StartupReport& startup_report() const { return engine_->startup_report(); }
    [[nodiscard]] EngineSnapshot snapshot(SnapshotOptions options = {}) const {
        return engine_->snapshot(options);
    }
    [[nodiscard]] std::optional<EngineSnapshot> try_snapshot(SnapshotOptions options = {}) const {
        return engine_->try_snapshot(options);
    }
    [[nodiscard]] bool is_available() const { return engine_->is_available(); }
    [[nodiscard]] std::uint32_t native_output_dim() const {
        return engine_->description().embedding_dim;
    }
    [[nodiscard]] ninfer::PleResidencyStatus ple_residency_status() const {
        return engine_->ple_residency_status();
    }

    // Executes one embedding batch against the Engine and translates Engine errors into the HTTP
    // ApiException contract.
    [[nodiscard]] ninfer::EmbeddingResult
    embed(ninfer::EmbeddingRequest request, const std::function<bool()>& is_cancelled = {}) const;

    void warmup();
    void request_stop() noexcept { engine_->request_stop(); }

private:
    product::ServeOptions options_;
    std::unique_ptr<ninfer::Engine> engine_;
};

} // namespace ninfer::serve

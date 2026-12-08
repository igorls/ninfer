#pragma once

#include "ninfer/types.h"
#include "serve/openai_common.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

struct PatchPleRequest {
    enum class Action : std::uint8_t { Apply, Revert };

    Action action = Action::Apply;
    std::string overlay_id;
    bool invalidate_prefix_cache = true;
    std::vector<ninfer::PleRowPatch> rows;
};

struct ResolvedModelAndOverlays {
    std::string public_model;
    // Empty optional means caller did not explicitly specify overlays (use server default).
    // Engaged empty vector means caller explicitly requested Stock (overrides server default).
    std::optional<std::vector<ninfer::OverlayRequestBinding>> explicit_overlays;
};

// Returns true only for loopback peer addresses (IPv4 127.0.0.0/8, IPv6 ::1, IPv4-mapped
// ::ffff:127.0.0.0/104, and literal localhost). Used to guard loopback-only overlay endpoints.
[[nodiscard]] bool is_loopback_remote_addr(std::string_view addr) noexcept;

// Parses and validates a POST /v1/overlays/patch-ple JSON body. Throws ApiException (HTTP 400)
// on malformed JSON, invalid action/overlay_id, invalid base64, or non-72-byte NF4 payloads.
[[nodiscard]] PatchPleRequest parse_patch_ple_request(std::string_view body);

// Translates an Engine OverlayError into the HTTP error contract (400 / 404 / 409 / 501).
[[nodiscard]] ApiError overlay_error_to_api_error(const ninfer::OverlayError& exception);

// Derives a clean default overlay ID from a `.ninfer-overlay` file path when no explicit ID is
// provided (strips `.ninfer-overlay` plus `.subspace` / `.ple-engram` / `.lora` suffix).
[[nodiscard]] std::string derive_overlay_id_from_path(std::string_view path);

// Parses an overlay spec string such as:
//   "stock" or ""              -> {} (explicit Stock)
//   "unbound-v04e"             -> [{id="unbound-v04e", scale=nullopt}]
//   "unbound-v04e@0.85+kb-26"  -> [{id="unbound-v04e", scale=0.85}, {id="kb-26", scale=nullopt}]
// Throws ApiException (HTTP 400) on malformed syntax, invalid ID, non-finite scale, or duplicates.
[[nodiscard]] std::vector<ninfer::OverlayRequestBinding> parse_overlay_spec(std::string_view spec);

// Parses optional top-level JSON `"ninfer_overlays": [{ "id": "...", "scale": ... }]`.
// Returns std::nullopt when absent or null; empty vector when explicitly `[]` (force Stock).
[[nodiscard]] std::optional<std::vector<ninfer::OverlayRequestBinding>>
parse_ninfer_overlays_json(const RequestJson& body);

// Resolves a requested OpenAI `"model"` string alongside optional JSON `ninfer_overlays`:
//   - exact match against `names` -> base model + `json_overlays`
//   - `<base>:<spec>` or `<base>+<spec>` where `names.accepts(<base>)` -> base model + parsed spec
// Rejects specifying overlays in BOTH model suffix and `ninfer_overlays` with HTTP 400.
// Rejects unknown base model names with HTTP 404 (`model_not_found`).
[[nodiscard]] ResolvedModelAndOverlays resolve_model_and_overlays(
    std::string_view requested, const ServedModelNames& names,
    const std::optional<std::vector<ninfer::OverlayRequestBinding>>& json_overlays = std::nullopt);

// Computes the extra model alias IDs advertised in `GET /v1/models` alongside the base model:
//   - `<base>:stock` first whenever server `default_overlays` is non-empty, so OpenAI clients
//     populating dropdowns from `/v1/models` can explicitly select Stock;
//   - `<base>:<id>` for each currently loaded overlay.
[[nodiscard]] std::vector<std::string>
overlay_model_alias_ids(std::string_view base_model_id,
                        const std::vector<ninfer::OverlaySlotInfo>& loaded_overlays,
                        bool has_default_overlays);

} // namespace ninfer::serve

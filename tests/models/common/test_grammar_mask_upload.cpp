#include "models/common/grammar_mask_upload.h"
#include "text/grammar.h"

#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Custom state constraint that can selectively reject a single token ID even when XGrammar allows
// the entire vocabulary.
class SelectiveStateConstraint final : public ninfer::text::GrammarStateConstraint {
public:
    explicit SelectiveStateConstraint(std::int32_t forbidden_id, bool active)
        : forbidden_id_(forbidden_id), active_(active), committed_active_(active) {}

    bool filter(std::span<std::uint32_t> mask) override {
        if (!active_) return false;
        const auto word = static_cast<std::size_t>(forbidden_id_) / 32;
        const auto bit  = std::uint32_t{1} << (static_cast<std::uint32_t>(forbidden_id_) % 32);
        if ((mask[word] & bit) != 0) {
            mask[word] &= ~bit;
            return true;
        }
        return false;
    }

    bool accept(std::string_view bytes) override {
        if (bytes == "!") active_ = true;
        return true;
    }

    void confirm() noexcept override { committed_active_ = active_; }
    void discard() noexcept override { active_ = committed_active_; }

private:
    std::int32_t forbidden_id_;
    bool active_;
    bool committed_active_;
};

// Simulates GPU grammar_masks VRAM buffer [slots, max_width, words] + verifies bit-exact oracle.
struct FakeDeviceMasks {
    std::size_t slots = 0, max_width = 0, words = 0, vocab = 0;
    std::vector<std::uint32_t> vram;
    std::size_t upload_calls = 0;
    std::size_t memset_calls = 0;

    FakeDeviceMasks(std::size_t s, std::size_t w, std::size_t wd, std::size_t v)
        : slots(s), max_width(w), words(wd), vocab(v), vram(s * w * wd, 0xDEADBEEFu) {}

    const std::uint32_t* slot_ptr(std::size_t slot) const {
        return vram.data() + slot * max_width * words;
    }

    std::uint32_t* slot_ptr(std::size_t slot) { return vram.data() + slot * max_width * words; }

    ninfer::models::GrammarMaskUploadResult
    apply(ninfer::models::GrammarMaskUploadCache& cache, std::size_t slot,
          const ninfer::runtime::DecisionInput::Row& row) {
        return cache.apply(
            slot, row, slot_ptr(slot), words,
            [&](std::size_t start_pos, std::size_t count, std::span<const std::uint32_t> data) {
                ++upload_calls;
                require(data.size() == count * words, "upload_run span mismatch");
                std::copy(data.begin(), data.end(), slot_ptr(slot) + start_pos * words);
            },
            [&](std::size_t start_pos, std::size_t count) {
                ++memset_calls;
                std::fill_n(slot_ptr(slot) + start_pos * words, count * words, ~std::uint32_t{0});
            });
    }

    // Evaluates what selection.cu / candidate_logprobs sees for token `id` at `(slot, pos)`.
    bool gpu_allows(const ninfer::models::GrammarMaskUploadResult& applied, std::size_t pos,
                    std::size_t id) const {
        if (applied.mask.words == nullptr) return true;
        const auto* row = applied.mask.words + pos * static_cast<std::size_t>(applied.mask.stride);
        return ((row[id / 32] >> (id % 32)) & 1u) != 0;
    }
};

ninfer::runtime::DecisionInput::Row to_row(std::uint32_t member, std::uint32_t positions,
                                           ninfer::text::GrammarMaskBatch batch) {
    ninfer::runtime::DecisionInput::Row row;
    row.member                = member;
    row.positions             = positions;
    row.dead_positions        = batch.dead_positions;
    row.constrained_positions = batch.constrained_positions;
    row.broadcast_key         = batch.broadcast_key;
    row.words                 = std::move(batch.words);
    return row;
}

void test_custom_state_soundness() {
    // Vocab with NO special tokens: tokens 0="a", 1="b", 2="!", 3=EOS.
    // Grammar allows ("a" | "b" | "!")* -> XGrammar FillNextTokenBitmask() returns false (all-1s).
    ninfer::text::GrammarCompiler compiler({"a", "b", "!", ""}, {3}, 1024 * 1024);
    const auto build = [&] {
        return compiler.build_constraint(
            ninfer::OutputConstraint::grammar("root ::= (\"a\" | \"b\" | \"!\")*"));
    };

    // Case A: state->filter clears NO bits -> truly unconstrained (0 bytes).
    {
        auto session = compiler.compile_model(
            "custom_inactive", build, {}, {},
            std::make_unique<SelectiveStateConstraint>(1, /*active=*/false));
        const auto batch = session->masks({});
        require(batch.constrained_positions == 0 && batch.broadcast_key == 0 && batch.words.empty(),
                "inactive custom state should remain unconstrained");
        // Mixed draft: pos 0 unconstrained, draft "!" activates custom state so pos 1 forbids "b".
        const auto mixed = session->masks(std::array<std::int32_t, 1>{2});
        require(mixed.constrained_positions == 0b0010u && mixed.broadcast_key == 0 &&
                    mixed.words.size() == 1 && (mixed.words[0] & (1u << 1)) == 0 &&
                    (mixed.words[0] & (1u << 0)) != 0,
                "custom state activation on draft pos 1 was missed");
        // Rollback must restore inactive (unconstrained) state!
        const auto restored = session->masks({});
        require(restored.constrained_positions == 0 && restored.words.empty(),
                "custom state did not roll back after draft activation");
    }

    // Case B: state->filter clears token 1 even though XGrammar returned false -> MUST be marked
    // constrained (100% soundness!).
    {
        auto session = compiler.compile_model(
            "custom_active", build, {}, {},
            std::make_unique<SelectiveStateConstraint>(1, /*active=*/true));
        const auto batch = session->masks({});
        require(batch.constrained_positions == 1u && batch.broadcast_key >= 2 &&
                    batch.words.size() == 1 && (batch.words[0] & (1u << 1)) == 0 &&
                    (batch.words[0] & (1u << 0)) != 0 && (batch.words[0] & (1u << 3)) != 0,
                "active custom state filtering was falsely treated as unconstrained");
    }
}

void test_qwen_think_and_tool_call_upload_skip() {
    // Build a realistic byte+special vocabulary mimicking Qwen4 thinking + tool calling:
    // - 0..127: ASCII bytes
    // - 128: "</think>" (text framing special)
    // - 129: "<tool_call>" (text framing special)
    // - 130: "</tool_call>" (text framing special)
    // - 131: EOS (stop token)
    // - 132..135: forbidden chat/media special tokens (empty strings -> special_token_ids_)
    std::vector<std::string> vocab;
    for (int c = 0; c < 128; ++c) vocab.emplace_back(1, static_cast<char>(c));
    const std::int32_t kThinkClose = 128;
    const std::int32_t kToolOpen   = 129;
    const std::int32_t kToolClose  = 130;
    const std::int32_t kEos        = 131;
    vocab.emplace_back("</think>");
    vocab.emplace_back("<tool_call>");
    vocab.emplace_back("</tool_call>");
    vocab.emplace_back(); // EOS
    for (int i = 0; i < 4; ++i) vocab.emplace_back(); // forbidden specials

    ninfer::text::GrammarCompiler compiler(vocab, {kEos}, 4 * 1024 * 1024);

    // Build a realistic thinking + JSON-schema <tool_call> grammar matching Qwen4's framing
    // (reasoning_prefix("</think>") + TagDispatch("<tool_call>" -> JSON schema + "</tool_call>")).
    const auto json_constraint = ninfer::OutputConstraint::json_schema(
        R"({"type":"object","properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":false})");
    auto session = compiler.compile_model(
        "qwen_think_tool_upload_test",
        [&]() -> xgrammar::Grammar {
            auto json = compiler.build_constraint(json_constraint);
            return xgrammar::Grammar::Concat(
                {xgrammar::Grammar::FromEBNF(R"(root ::= "<tool_call>\n<function=lookup>\n")",
                                             "root"),
                 json,
                 xgrammar::Grammar::FromEBNF(R"(root ::= "\n</function>\n</tool_call>")", "root")});
        },
        "</think>", {}, {});
    const std::size_t words = session->mask_words();
    const std::size_t mask_bytes = words * sizeof(std::uint32_t);

    ninfer::models::GrammarMaskUploadCache cache;
    cache.reset(/*max_slots=*/2, /*max_width=*/8);
    FakeDeviceMasks device(2, 8, words, vocab.size());

    // Simulate 50 speculative decode rounds (width 4 = 200 draft positions) of <think> prose!
    const std::array<std::int32_t, 3> think_drafts{'t', 'h', 'i'};
    std::size_t total_uploaded = 0;
    for (int round = 0; round < 50; ++round) {
        auto batch = session->masks(think_drafts);
        require(batch.dead_positions == 0 && batch.constrained_positions == 0b1111u &&
                    batch.broadcast_key >= 2 && batch.words.size() == words,
                "Qwen <think> prose round did not deduplicate to a single broadcast mask");
        const auto row = to_row(0, 4, std::move(batch));
        require(ninfer::runtime::valid_decision_row(row, 4, words),
                "broadcast row failed DecisionInput validation");
        const auto applied = device.apply(cache, 0, row);
        session->uploaded(applied.uploaded_bytes);
        total_uploaded += applied.uploaded_bytes;
        require(applied.mode == ninfer::models::GrammarMaskMode::Broadcast &&
                    applied.mask.stride == 0 && applied.mask.words == device.slot_ptr(0),
                "broadcast round did not configure stride-0 GPU mask");
        if (round == 0) {
            require(applied.uploaded_bytes == mask_bytes, "first <think> round must upload 1 mask");
        } else {
            require(applied.uploaded_bytes == 0,
                    "subsequent <think> rounds must upload 0 bytes via VRAM cache hit");
        }

        // Verify bit-exact equivalence against dense oracle across all 4 positions!
        std::vector<std::uint32_t> oracle(4 * words);
        require(session->masks(think_drafts, oracle) == 0, "oracle failed on <think> prose");
        for (std::size_t p = 0; p < 4; ++p) {
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                const bool expected = ((oracle[p * words + id / 32] >> (id % 32)) & 1u) != 0;
                require(device.gpu_allows(applied, p, id) == expected,
                        "GPU broadcast mask diverged from oracle during <think>");
            }
        }
        session->accept(std::array<std::int32_t, 2>{'o', 'k'});
        session->confirm();
    }
    require(total_uploaded == mask_bytes && device.upload_calls == 1 && device.memset_calls == 0,
            "200 <think> positions should upload exactly 1 mask total");
    // Observation: 50 rounds * 4 positions * 2 (compact + oracle call) = 400 positions,
    // upload_bytes == exactly 1 mask.
    require(session->observation().mask_upload_bytes == mask_bytes,
            "ConstraintObservation::mask_upload_bytes did not record exact uploaded bytes");

    // Transition window: pos 0 in <think>, draft 0 is </think>, draft 1 is <tool_call>,
    // draft 2 is '\n' -> enters constrained <function=lookup> framing!
    const std::array<std::int32_t, 3> enter_tool{kThinkClose, kToolOpen, '\n'};
    {
        auto batch = session->masks(enter_tool);
        require(batch.dead_positions == 0 && batch.constrained_positions == 0b1111u &&
                    batch.broadcast_key == 0 && batch.words.size() == 4 * words,
                "transition into <tool_call> did not switch to per-position masks");
        const auto row = to_row(0, 4, std::move(batch));
        require(ninfer::runtime::valid_decision_row(row, 4, words),
                "per-position transition row failed validation");
        const auto applied = device.apply(cache, 0, row);
        require(applied.mode == ninfer::models::GrammarMaskMode::PerPosition &&
                    applied.mask.stride == static_cast<std::int32_t>(words) &&
                    applied.uploaded_bytes == 4 * mask_bytes,
                "per-position transition did not upload 4 masks");
        // Verify bit-exact match against dense oracle for all 4 positions (including inside
        // <tool_call>!).
        std::vector<std::uint32_t> oracle(4 * words);
        require(session->masks(enter_tool, oracle) == 0, "oracle failed on <tool_call> entry");
        for (std::size_t p = 0; p < 4; ++p) {
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                const bool expected = ((oracle[p * words + id / 32] >> (id % 32)) & 1u) != 0;
                require(device.gpu_allows(applied, p, id) == expected,
                        "GPU per-position mask diverged from oracle on <tool_call> entry");
            }
        }
        // PerPosition overwrote slot (0,0) -> cache key invalidated! A subsequent <think> broadcast
        // MUST re-upload (not falsely reuse stale key)!
        auto after_rollback = session->masks(think_drafts);
        const auto row2     = to_row(0, 4, std::move(after_rollback));
        const auto reupload = device.apply(cache, 0, row2);
        require(reupload.uploaded_bytes == mask_bytes,
                "PerPosition write failed to invalidate prior Broadcast cache key");
    }

    // Commit </think> + <tool_call>\n<function=lookup>\n{"q":" and verify constrained JSON
    // value masks match oracle identically.
    session->accept(kThinkClose);
    session->accept(kToolOpen);
    for (char c : std::string_view("\n<function=lookup>\n{\"q\":\"")) {
        session->accept(static_cast<unsigned char>(c));
    }
    session->confirm();
    const std::array<std::int32_t, 3> value_drafts{'h', 'i', '"'};
    {
        auto batch     = session->masks(value_drafts);
        const auto row = to_row(0, 4, std::move(batch));
        require(ninfer::runtime::valid_decision_row(row, 4, words),
                "constrained tool parameter row failed validation");
        const auto applied = device.apply(cache, 0, row);
        std::vector<std::uint32_t> oracle(4 * words);
        require(session->masks(value_drafts, oracle) == 0, "oracle failed inside <tool_call>");
        for (std::size_t p = 0; p < 4; ++p) {
            for (std::size_t id = 0; id < vocab.size(); ++id) {
                const bool expected = ((oracle[p * words + id / 32] >> (id % 32)) & 1u) != 0;
                require(device.gpu_allows(applied, p, id) == expected,
                        "GPU mask diverged from oracle inside <tool_call> parameter");
            }
        }
    }
    (void)kToolClose;
}

void test_mixed_unconstrained_gpu_cache_protocol() {
    // Directly exercise GrammarMaskUploadCache for:
    // 1. All-unconstrained -> {nullptr, 0}, 0 upload bytes, 0 memsets.
    // 2. Mixed window (pos 0 unconstrained, pos 1..3 constrained) -> 1 memset (pos 0) + 1 coalesced
    //    upload_run (pos 1..3 = 3 masks), pos 0 allows all tokens.
    // 3. Repeated mixed window with pos 0 still unconstrained -> 0 memsets (pos 0 cached as
    //    kAllOnesGrammarMaskKey!).
    constexpr std::size_t kWords = 4;
    ninfer::models::GrammarMaskUploadCache cache;
    cache.reset(2, 4);
    FakeDeviceMasks device(2, 4, kWords, 128);

    // 1. All-unconstrained row.
    ninfer::runtime::DecisionInput::Row free_row{
        .member = 0, .positions = 4, .dead_positions = 0, .constrained_positions = 0,
        .broadcast_key = 0, .words = {}};
    require(ninfer::runtime::valid_decision_row(free_row, 4, kWords), "free row validation");
    const auto r_free = device.apply(cache, 0, free_row);
    require(r_free.mode == ninfer::models::GrammarMaskMode::Unconstrained &&
                r_free.mask.words == nullptr && r_free.mask.stride == 0 &&
                r_free.uploaded_bytes == 0 && device.upload_calls == 0 && device.memset_calls == 0,
            "all-unconstrained row must skip both H2D upload and memset");

    // 2. Mixed window: pos 0 unconstrained, pos 1..3 constrained (3 contiguous masks -> 1 upload).
    ninfer::runtime::DecisionInput::Row mixed_row{
        .member                = 0,
        .positions             = 4,
        .dead_positions        = 0,
        .constrained_positions = 0b1110u,
        .broadcast_key         = 0,
        .words                 = std::vector<std::uint32_t>(3 * kWords, 0x00000005u)};
    require(ninfer::runtime::valid_decision_row(mixed_row, 4, kWords), "mixed row validation");
    const auto r_mix1 = device.apply(cache, 0, mixed_row);
    require(r_mix1.mode == ninfer::models::GrammarMaskMode::PerPosition &&
                r_mix1.mask.stride == static_cast<std::int32_t>(kWords) &&
                r_mix1.uploaded_bytes == 3 * kWords * 4 && device.upload_calls == 1 &&
                device.memset_calls == 1,
            "mixed row must coalesce constrained run and memset unconstrained pos 0");
    require(device.gpu_allows(r_mix1, 0, 0) && device.gpu_allows(r_mix1, 0, 127),
            "unconstrained pos 0 in mixed row must allow all tokens");
    require(device.gpu_allows(r_mix1, 1, 0) && !device.gpu_allows(r_mix1, 1, 1) &&
                device.gpu_allows(r_mix1, 1, 2),
            "constrained pos 1 in mixed row lost bitmask");

    // 3. Second mixed row with pos 0 still unconstrained -> skips redundant memset on pos 0!
    const auto r_mix2 = device.apply(cache, 0, mixed_row);
    require(r_mix2.uploaded_bytes == 3 * kWords * 4 && device.upload_calls == 2 &&
                device.memset_calls == 1,
            "cached all-ones pos 0 should skip redundant memset");
}

} // namespace

int main() {
    try {
        test_custom_state_soundness();
        test_qwen_think_and_tool_call_upload_skip();
        test_mixed_unconstrained_gpu_cache_protocol();
        std::cout << "grammar_mask_upload: unconstrained skip, custom state soundness, "
                     "Qwen <think> broadcast VRAM dedup, and mixed draft windows passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

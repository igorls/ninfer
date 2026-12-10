#pragma once

#include "serve/generation_service.h"
#include "serve/request.h"
#include "product/systemone_policy.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {

// TypeSafe System One (`POST /v1/systemone`) served from next-token probabilities. The request,
// answer and error shapes follow TypeSafe's published contract (openapi.json 0.2.0, images from
// Jev 1.14) and the behaviour of its hosted jev service, so a client written for Jev runs
// unchanged.

using SystemOneJson = nlohmann::ordered_json;

// Image assets (Jev 1.14). `assets` maps opaque reference strings to images; wherever a reference
// appears as plain text in a string of `state`, a question's `instructions` or its `criteria`,
// the model sees the image there. A request with assets needs this header set to `true`.
inline constexpr const char* kSystemOneImagesHeader         = "TypeSafe-Danger-Zone-Images";
inline constexpr const char* kSystemOnePromptCacheKeyHeader = "X-Prompt-Cache-Key";
constexpr std::size_t kMaximumAssetReferenceBytes           = 1024;
constexpr std::size_t kMaximumAssetReferencesBytes  = 65536; // all references together
constexpr std::size_t kMaximumAssetImageBytes       = 16ULL << 20; // per image, after base64
constexpr std::size_t kMaximumImagesBytes           = 32ULL << 20; // all distinct images
// Image bytes with every reference expanded, `state` counted once (Jev's expanded-request limit),
// and the number of references, which bounds the copies a prompt can hold.
constexpr std::size_t kMaximumExpandedImagesBytes = 32ULL << 20;
constexpr std::size_t kMaximumImageOccurrences    = 1024;

struct SystemOneImage {
    std::string reference;
    std::string media_type; // e.g. "image/png" or "image/jpeg"
    // Decoded image bytes with JPEG EXIF orientation cleared: TypeSafe drops image metadata, so
    // the model sees the stored pixel grid. Shared across internal branches without base64 churn.
    std::shared_ptr<const std::vector<std::uint8_t>> raw_bytes;
    std::size_t bytes = 0; // decoded size

    // Lazily formats a base64 data URI for external Chat Completions JSON rendering and tests.
    [[nodiscard]] std::string data_uri() const;
};

// Prompt content in reading order: text, and images by index into SystemOneRequest::images.
// Adjacent text is merged and no text part is empty, so content without images is one text
// part (or none) whose bytes are the whole text.
class SystemOneContent {
public:
    struct Part {
        std::string text;
        std::optional<std::size_t> image;

        bool operator==(const Part&) const = default;
    };

    SystemOneContent() = default;
    SystemOneContent(std::string text); // NOLINT(google-explicit-constructor): text is content
    SystemOneContent(const char* text) : SystemOneContent(std::string(text)) {} // NOLINT

    SystemOneContent& operator+=(const SystemOneContent& other);
    void append_text(std::string_view text);
    void append_image(std::size_t image);

    [[nodiscard]] const std::vector<Part>& parts() const noexcept { return parts_; }
    [[nodiscard]] bool empty() const noexcept { return parts_.empty(); }
    [[nodiscard]] bool has_images() const noexcept;
    // The text with images left out: for content without images, all of it.
    [[nodiscard]] std::string text() const;
    // Whether this is exactly `text`, with no image.
    [[nodiscard]] bool is_text(std::string_view text) const;

    friend SystemOneContent operator+(SystemOneContent lhs, const SystemOneContent& rhs) {
        lhs += rhs;
        return lhs;
    }

private:
    std::vector<Part> parts_;
};

// A multipart/form-data part other than `request`. Views borrow the HTTP request.
struct SystemOneUpload {
    std::string_view name;
    std::string_view content_type; // empty when the part declares none
    std::string_view content;
};

// What a request carries beside its JSON body.
struct SystemOneTransport {
    bool images_enabled = false; // `TypeSafe-Danger-Zone-Images: true`
    std::string prompt_cache_key; // optional `X-Prompt-Cache-Key` header hint
    std::vector<SystemOneUpload> uploads;
};

// TypeSafe accepts 1 to 255 options per Choice and 1 to 10 levels per Score. It bounds the number
// of questions only by tokens; here every question is its own branch, so a count bound keeps one
// call from occupying the Engine indefinitely. The bound sits above what Jev's 64k-token budget
// admits (about 4,900 one-line questions).
constexpr std::size_t kMaximumSystemOneQuestions = 8192;
constexpr std::size_t kMaximumSystemOneChoices   = 255;
constexpr std::size_t kMaximumScoreLevels        = 10;
// Options up to this count are labelled A-Z, a-z, 0-9: one native token each. Larger sets use a
// letter and a digit (A0 ... Z9), whose log-probability is log P(letter) + log P(digit | letter).
constexpr std::size_t kSingleTokenChoiceLabels = 62;

// A rejection in TypeSafe's wire shape: the HTTP status Jev returns and FastAPI's `detail`, which
// is a list of validation errors (422), a rule message (400), or an `error_type` object.
class SystemOneError : public std::exception {
public:
    SystemOneError(int status, SystemOneJson detail);

    [[nodiscard]] int status() const noexcept { return status_; }
    [[nodiscard]] const SystemOneJson& detail() const noexcept { return detail_; }
    [[nodiscard]] SystemOneJson body() const { return SystemOneJson{{"detail", detail_}}; }
    [[nodiscard]] const char* what() const noexcept override { return message_.c_str(); }

private:
    int status_ = 400;
    SystemOneJson detail_;
    std::string message_;
};

// 400 with a plain message, the form Jev uses for rule violations such as too many choices.
[[noreturn]] void systemone_rule_error(std::string message);
// 400 {"error_type": "api_usage_error", "message": ...}.
[[noreturn]] void systemone_usage_error(std::string message);
// 413 {"error_type": "api_usage_error", "message": ...}: an image or reference over its limit.
[[noreturn]] void systemone_too_large(std::string message);
// Engine, transport and authentication failures carried as ApiError, in TypeSafe's shape.
[[nodiscard]] SystemOneError systemone_error_from(const ApiError& error);
[[nodiscard]] SystemOneError systemone_missing_api_key();
[[nodiscard]] SystemOneError systemone_invalid_api_key();
[[nodiscard]] SystemOneError systemone_method_not_allowed();

enum class SystemOneQuestionType : std::uint8_t {
    Noul,
    Choice,
    Score,
    Box,
};

struct SystemOneChoiceOption {
    std::string key;
    SystemOneContent description; // prompt content; empty when the option is undescribed
    std::string label;            // "A" (one token) or "A0" (letter token, then digit token)
};

struct SystemOneQuestion {
    std::string id;
    SystemOneQuestionType type = SystemOneQuestionType::Noul;
    SystemOneContent instructions; // prompt content; empty when not given
    // Noul
    SystemOneContent true_criteria;
    SystemOneContent false_criteria;
    // Choice
    std::vector<SystemOneChoiceOption> choice_options;
    bool two_token_labels = false;
    // Score: prompt content per level, and the levels exactly as sent for the answer's legend.
    std::vector<SystemOneContent> score_levels;
    SystemOneJson score_legend = SystemOneJson::array();
};

// NInfer extension: how a question is decided beyond the single native readout. `Averaged` reads
// each question through three prompts (the native prompt, a lettered prompt with the option order
// rotated by one, and an evidence/criterion framing) and averages their renormalised
// distributions. A positive `reasoning_budget` escalates a question whose averaged distribution
// has normalised entropy above `escalate_entropy` to a bounded-thinking generation and mixes its
// answer in at `answer_weight`. Both apply to questions with at most kMaximumPolicyOptions
// options; other questions keep the native readout.
constexpr std::size_t kMaximumPolicyOptions = 26;

struct SystemOneRequest {
    SystemOneContent state;
    // The assets in request order; content parts refer to them by index.
    std::vector<SystemOneImage> images;
    double temperature = 1.0;
    std::vector<SystemOneQuestion> questions;
    ninfer::product::SystemOnePolicy policy;
    // Optional cache hint supplied via `X-Prompt-Cache-Key` (never a JSON body field).
    std::string prompt_cache_key;
};

// Whether the first branch should publish the shared `state` prefix checkpoint. Always false for
// read-only callers (e.g. `/v1/rerank`) and unkeyed single-question text-only requests (which have
// no sibling questions, images, or `X-Prompt-Cache-Key` to amortize checkpoint storage).
[[nodiscard]] bool should_publish_systemone_state(const SystemOneRequest& request,
                                                  bool read_only) noexcept;
// Whether to place a mid-prompt cache breakpoint right after `state` (splitting prefill into
// state + question passes). Only warranted when sibling questions, images, or an explicit cache
// key can reuse the shared `state` prefix; unkeyed text-only 1Q stays a single unsplit forward.
[[nodiscard]] bool should_split_systemone_state_prefix(const SystemOneRequest& request,
                                                       bool read_only) noexcept;

// Parses the JSON body text; malformed or empty bodies fail with Jev's 422 `json_invalid`/`missing`.
[[nodiscard]] SystemOneJson parse_systemone_body(std::string_view text);
// Validates a request against TypeSafe's schema (422, every violation listed) and rules (400,
// 413 for an image or reference over its limit). `temperature` and `policy` are the only
// accepted fields beyond TypeSafe's own; a request without `policy` takes `defaults`. Assets
// read their `part` from `transport.uploads`, which must each be named by exactly one asset.
[[nodiscard]] SystemOneRequest parse_systemone_request(const SystemOneJson& body,
                                                       const ninfer::product::SystemOnePolicy& defaults = {},
                                                       const SystemOneTransport& transport = {});
// Whether a `TypeSafe-Danger-Zone-Images` header value turns images on.
[[nodiscard]] bool systemone_images_enabled(std::string_view header_value);
// The model identity an answer reports: the served id, with `-t<T>` when the candidate logits are
// scaled. Requested names (`jev-latest`, the served id, anything else) never change execution.
[[nodiscard]] std::string systemone_executed_model(std::string_view served_model_id,
                                                   double temperature);

[[nodiscard]] std::string choice_label_for_index(std::size_t index, bool two_token_labels);
// The tokens read at the first answer position: the option labels, the distinct label letters for
// two-token labels, "Yes"/"No" for a Noul and the level digits for a Score.
[[nodiscard]] std::vector<std::string> first_token_candidates(const SystemOneQuestion& question);

struct SystemOneTurn {
    enum class Role : std::uint8_t { System, User, Assistant };
    // Optional in-turn prefix cache boundary inside `content.parts()[part]`, placed right after
    // `text_bytes` bytes (or after the image part when `parts()[part].image` is set). Lowering
    // splits that text part into two adjacent text parts with zero separator, keeping rendered
    // bytes and tokens 100% identical while publishing a MessagePartBoundary checkpoint.
    struct PrefixBreakpoint {
        std::size_t part       = 0;
        std::size_t text_bytes = 0;
    };

    Role role = Role::User;
    SystemOneContent content;
    bool cache_breakpoint = false; // an explicit prompt-cache boundary after this turn
    std::optional<PrefixBreakpoint> prefix_breakpoint;
};
using SystemOneMessages = std::vector<SystemOneTurn>;

struct SystemOneBranchOptions {
    std::uint32_t max_tokens = 1;
    bool logprobs            = true;
    std::vector<ninfer::TokenId> candidates;
    bool publish              = false;
    bool explicit_cache_hint  = true;
    bool allow_packed_prefill = true;
    bool enable_thinking      = false;
    std::optional<std::uint32_t> thinking_budget;
    ninfer::PromptContinuationMode continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    std::optional<ninfer::OutputConstraint> constraint;
    std::string constraint_param;
};

// Lowers System One turns and decoded image bytes directly into a protocol-neutral
// GenerationRequest, bypassing OpenAI JSON serialisation/parsing and base64 round-trips.
[[nodiscard]] GenerationRequest
build_systemone_generation_request(const SystemOneMessages& messages,
                                   const std::vector<SystemOneImage>& images,
                                   const SystemOneBranchOptions& options);

// The Chat Completions messages a prompt runs as. Content without images stays a string, so a
// text-only prompt keeps its bytes; images become `image_url` parts with the asset's data URI.
[[nodiscard]] nlohmann::ordered_json systemone_chat_messages(const SystemOneMessages& messages,
                                                             const std::vector<SystemOneImage>& images);

// The shared prefix: the evaluation system prompt with the state. Chat templates and the media
// route take images only in user turns, so a state with images moves into a user turn.
[[nodiscard]] SystemOneMessages build_systemone_messages(const SystemOneRequest& request);
[[nodiscard]] SystemOneContent build_question_prompt(const SystemOneQuestion& question);

// Policy readouts. Options are listed in policy order: a Noul as `no`, `yes`; a Choice by key in
// request order; a Score by level index. Letter j names option (j + rotation) mod n.
struct SystemOneLetterPrompt {
    SystemOneMessages messages;
    std::vector<std::string> letters; // candidate tokens in letter order
    std::vector<std::size_t> options; // option index of each letter
};
[[nodiscard]] std::size_t policy_option_count(const SystemOneQuestion& question);
// `framed` selects the evidence/criterion rendering; otherwise the lettered decision prompt.
[[nodiscard]] SystemOneLetterPrompt build_letter_prompt(const SystemOneRequest& request,
                                                        const SystemOneQuestion& question,
                                                        std::size_t rotation, bool framed);
// The native branch's distribution (P(Yes) first for a Noul) in policy option order.
[[nodiscard]] std::vector<double> native_to_option_order(const SystemOneQuestion& question,
                                                         std::vector<double> probabilities);
// Entropy divided by log(n); 0 for fewer than two options.
[[nodiscard]] double normalized_entropy(const std::vector<double>& probabilities);
[[nodiscard]] std::vector<double>
average_distributions(const std::vector<std::vector<double>>& members);
// The letter a bounded-reasoning answer names: exactly one declared letter, optionally followed
// by '.' or ')', surrounded by whitespace only.
[[nodiscard]] std::optional<std::size_t> parse_letter_answer(std::string_view text,
                                                             const std::vector<std::string>& letters);

// The first question bills its whole prompt, which holds the shared state. A later branch bills
// only the tokens past a prefix-cache hit, so the state is not charged once per question.
[[nodiscard]] std::int64_t systemone_billed_input_tokens(int prompt_tokens,
                                                         std::uint32_t cached_tokens, bool first);
[[nodiscard]] std::vector<double> softmax_probabilities(const std::vector<double>& logprobs,
                                                        double temperature = 1.0);
// Confidence is one minus the expected distance from the most probable answer, relative to the
// same distance for a uniform distribution: the 0/1 distance between options for a Choice and the
// level distance |i - k| for a Score. Both reproduce every confidence jev-1.13 returns.
[[nodiscard]] double calculate_choice_confidence(const std::vector<double>& probabilities);
[[nodiscard]] double calculate_score_confidence(const std::vector<double>& probabilities);
[[nodiscard]] double calculate_expected_score(const std::vector<double>& probabilities);

// Box (Jev 1.14). Edges are fractions of the image from its top-left corner, left < right and
// top < bottom.
struct SystemOneBox {
    double top    = 0.0;
    double bottom = 0.0;
    double left   = 0.0;
    double right  = 0.0;
};

// The model grounds in Qwen-VL form, `[{"bbox_2d": [x1, y1, x2, y2], ...}]` with integers 0 to
// 1000 relative to the image. A Box generation continues the assistant turn after this head, held
// by `box_output_regex()` to four such integers and the closing bracket.
inline constexpr std::string_view kBoxAnswerHead = "```json\n[\n\t{\"bbox_2d\": [";
constexpr std::uint32_t kBoxCoordinateScale      = 1000;
[[nodiscard]] std::string box_output_regex();
// x1, y1, x2, y2 on the 0..1000 grid as edges: each clamped to [0, 1], swapped into order, and a
// degenerate edge pair widened by one grid step.
[[nodiscard]] SystemOneBox box_from_coordinates(const std::array<std::uint32_t, 4>& xyxy);

// P(digit d) over the whole vocabulary at one position; the remaining mass ends the number.
using SystemOneDigits = std::array<double, 10>;

// The greedy coordinates of a Box generation, in output order x1, y1, x2, y2, and each edge's digit
// distribution at every greedy prefix: path[e][k] is read before the edge's k-th digit and
// path[e][size] after its last one.
struct SystemOneBoxPath {
    std::array<std::string, 4> edges;
    std::array<std::vector<SystemOneDigits>, 4> path;
};
// Reads a generation position by position: the digit generated there (none for any other token)
// and the digit distribution it was drawn from. Nullopt unless four numbers are complete.
[[nodiscard]] std::optional<SystemOneBoxPath>
read_box_path(const std::vector<std::optional<int>>& digits,
              const std::vector<SystemOneDigits>& distributions);

// Box confidence: each edge's distribution over 0..1000 is read as a digit tree and scored with
// the Score confidence over 1001 levels, 1 - E|v - mode| / (floor(1001^2 / 4) / 1001); the box
// takes its least certain edge. Nodes below `kBoxTreePrune` path mass are not read.
constexpr double kBoxTreePrune = 1e-2;
// A Box costs a generation and its confidence reads (a median of about 56, a few hundred at most),
// so a request holds at most this many Box questions, and its reads share one budget: once spent,
// the remaining boxes answer with a null confidence, which TypeSafe's contract allows.
constexpr std::size_t kMaximumBoxQuestions = 64;
constexpr std::size_t kMaximumBoxReads     = 1024;

// One edge's tree. A node is the digit string read so far. Every string of three digits is a
// value except "100", which may still become 1000; "0" is a value on its own.
class SystemOneEdgeTree {
public:
    explicit SystemOneEdgeTree(double prune = kBoxTreePrune);
    // The next node whose digit distribution the tree needs, breadth first; nullopt when done.
    [[nodiscard]] std::optional<std::string> next() const;
    // Expands `node`, which must be the one next() names.
    void supply(const std::string& node, const SystemOneDigits& digits);
    // Seeds every prefix of `greedy` using the distributions already observed during greedy
    // generation, leaving only off-greedy nodes queued in BFS order.
    void seed_greedy_path(std::string_view greedy, std::span<const SystemOneDigits> greedy_path);
    // Drains all currently queued nodes in exact BFS order for batched execution.
    [[nodiscard]] std::vector<std::string> take_wave();
    // Supplies distributions for the exact wave previously returned by take_wave().
    void supply_wave(const std::vector<std::string>& nodes,
                     std::span<const SystemOneDigits> distributions);
    // Value -> probability mass reached so far, before normalisation.
    [[nodiscard]] const std::vector<std::pair<std::uint32_t, double>>& values() const noexcept {
        return values_;
    }
    [[nodiscard]] double confidence() const;
    [[nodiscard]] std::size_t supplied() const noexcept { return supplied_; }

private:
    void add_value(std::uint32_t value, double mass);
    void expand(const std::string& node, double mass, const SystemOneDigits& digits);

    double prune_;
    std::vector<std::pair<std::string, double>> pending_; // FIFO: node, path mass
    std::size_t front_ = 0;
    std::vector<std::pair<std::string, double>> active_wave_;
    std::vector<std::pair<std::uint32_t, double>> values_;
    std::size_t supplied_ = 0;
};

struct SystemOneBoxRead {
    std::size_t edge = 0;
    std::string prefix;
    std::string node;
};

// Coordinates all four independent edge trees of one Box question in deterministic cross-edge BFS
// waves (depth <= 2, or 3 only when "100" expands to "1000"), enforcing the shared read budget.
class SystemOneBoxConfidencePlanner {
public:
    SystemOneBoxConfidencePlanner(std::string_view head, const SystemOneBoxPath& path,
                                  double prune = kBoxTreePrune);

    // Returns the next cross-edge wave in deterministic (edge, bfs_order) order and deducts its
    // size from `reads_left`. Returns empty when all four trees finish or when the wave exceeds
    // `reads_left` (zeroing `reads_left` and marking confidence unavailable).
    [[nodiscard]] std::vector<SystemOneBoxRead> next_wave(std::size_t& reads_left);

    void supply_wave(std::span<const SystemOneDigits> distributions);

    [[nodiscard]] bool done() const noexcept { return done_; }
    [[nodiscard]] bool budget_exhausted() const noexcept { return exhausted_; }
    [[nodiscard]] std::optional<double> confidence() const;

private:
    std::array<std::string, 4> prefixes_;
    std::array<SystemOneEdgeTree, 4> trees_;
    std::array<std::vector<std::string>, 4> active_nodes_;
    std::size_t active_total_ = 0;
    bool done_                = false;
    bool exhausted_           = false;
};

struct SystemOneAnswer {
    // Per option (Choice) or level (Score) in request order; {P(yes)} for a Noul.
    std::vector<double> probabilities;
    // Box: the box and its confidence.
    SystemOneBox box;
    std::optional<double> confidence;
};

struct SystemOneUsage {
    std::int64_t input_tokens   = 0;
    std::int64_t output_tokens  = 0; // Box coordinates are generated
    std::uint64_t vision_tokens = 0;
    // Reported as `usage.policy` when a policy was active.
    bool policy                    = false;
    std::string readout            = "single";
    std::uint32_t escalated        = 0;
    std::uint32_t reasoning_tokens = 0;
};

[[nodiscard]] nlohmann::ordered_json
make_systemone_response_json(const SystemOneRequest& request, const std::string& model,
                             const std::vector<SystemOneAnswer>& answers,
                             const SystemOneUsage& usage);

// TypeSafe's `GET /v1/models` entries: the served id and the jev aliases a TypeSafe SDK sends.
[[nodiscard]] nlohmann::ordered_json systemone_model_entries(std::string_view served_model_id,
                                                             std::int64_t loaded_unix_seconds);

struct RequestLifetime;

// One in-process System One call: answers in question order, billed usage, and the first
// branch's lifetime so the HTTP response can outlive the handler's stack.
struct SystemOneExecution {
    std::vector<SystemOneAnswer> answers;
    SystemOneUsage usage;
    std::shared_ptr<RequestLifetime> lifetime;
};

// Coalesces per-branch GenerationOutcomes from one System One (or /v1/rerank) request into a
// single parent GenerationOutcome for request logging, metrics and operational logs.
//
// Accounting invariant:
//   - `prompt_tokens` equals the deduplicated billed input tokens of the request
//     (`systemone_billed_input_tokens`: full prompt for the primary branch and any independent
//     prompt-family roots, fresh uncached tokens for every shared-state follower branch).
//   - `stats.computed_prefill_tokens` sums actual GPU prefill tokens computed across all branches.
//   - `stats.reused_prompt_tokens` records inter-request prefix cache hits from the primary branch
//     plus any independent prompt-family roots (clamped to `prompt_tokens`), never inflating
//     inter-request hits with intra-request fan-out reuse (which is tracked separately in
//     `intra_request_reused_tokens()`). For completed branches where `prompt == reused + computed`,
//     this guarantees `reused_prompt_tokens + computed_prefill_tokens == prompt_tokens` and
//     unconditionally `0 <= reused_prompt_tokens <= prompt_tokens`.
//   - `stats.prefix_reuse_path` is `Checkpoint` iff `reused_prompt_tokens > 0`, else `Root`.
//   - `stats.timings.{prefill,decode,vision}_seconds` use the merged wall-clock union of active
//     branch windows when provided (preventing concurrent fan-out branches from inflating prefill
//     time and under-reporting tok/s), clamped to the request wall clock otherwise.
class SystemOneOutcomeAccumulator {
public:
    struct BranchWindow {
        double start_seconds = 0.0;
        double end_seconds   = 0.0;
    };

    void record(const GenerationOutcome& outcome, bool is_primary,
                std::optional<BranchWindow> window = std::nullopt,
                bool is_independent_root           = false);

    [[nodiscard]] std::size_t branch_count() const noexcept { return branch_count_; }
    [[nodiscard]] bool any_cancelled() const noexcept { return any_cancelled_; }
    [[nodiscard]] std::uint64_t intra_request_reused_tokens() const noexcept {
        return intra_request_reused_tokens_;
    }
    [[nodiscard]] std::uint64_t raw_prompt_tokens() const noexcept { return raw_prompt_tokens_; }
    [[nodiscard]] GenerationOutcome finalize(double wall_seconds,
                                             bool force_cancelled = false) const;

private:
    GenerationOutcome outcome_;
    std::size_t branch_count_                             = 0;
    bool have_primary_                                    = false;
    bool first_was_independent_root_                      = false;
    bool any_cancelled_                                   = false;
    bool all_have_windows_                                = true;
    std::int64_t deduplicated_prompt_tokens_              = 0;
    std::int64_t total_completion_tokens_                 = 0;
    std::int64_t total_reasoning_tokens_                  = 0;
    std::uint64_t total_computed_prefill_                 = 0;
    std::uint64_t raw_prompt_tokens_                      = 0;
    std::uint32_t first_reused_tokens_                    = 0;
    std::uint32_t primary_reused_tokens_                  = 0;
    std::uint64_t independent_nonprimary_reused_tokens_   = 0;
    std::uint64_t intra_request_reused_tokens_            = 0;
    double sum_prefill_seconds_                           = 0.0;
    double sum_decode_seconds_                            = 0.0;
    double sum_vision_seconds_                            = 0.0;
    std::vector<std::pair<double, double>> prefill_intervals_;
    std::vector<std::pair<double, double>> decode_intervals_;
    std::vector<std::pair<double, double>> vision_intervals_;
};

// Extracts vocabulary-wide candidate log-probabilities from a branch outcome. Returns nullopt when
// the branch was cancelled (or client_cancelled is true and the distribution is absent); throws
// std::runtime_error when a non-cancelled branch unexpectedly returns no candidate distribution.
[[nodiscard]] std::optional<std::vector<double>>
extract_systemone_candidate_logprobs(const GenerationOutcome& outcome, std::size_t expected,
                                     bool client_cancelled = false);

// Extracts the 10-digit probability distribution from one Box logprob position; throws
// std::runtime_error if the position does not carry 10 digit candidates.
[[nodiscard]] SystemOneDigits extract_systemone_box_digits(const TokenLogprobPosition& position);

// Extracts the 10-digit distribution from a single-token Box confidence read outcome. Returns
// nullopt when cancelled; throws std::runtime_error when a non-cancelled read returns no
// distribution.
[[nodiscard]] std::optional<SystemOneDigits>
extract_systemone_box_read_digits(const GenerationOutcome& outcome, bool client_cancelled = false);

} // namespace ninfer::serve

#include "models/muse_glimmer/frontend/chat_template.h"

#include "models/common/frontend/media_cache.h"
#include "models/muse_glimmer/frontend/resources.h"

#include <algorithm>
#include <set>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace ninfer::models::muse_glimmer {
namespace {
using Json = nlohmann::ordered_json;

struct NormalizedParams {
    Json context;
    bool thinking_enabled  = true;
    bool preserve_thinking = true;
};

NormalizedParams template_parameters(const PromptOptions& options, const Json& tokens) {
    auto context = models::frontend::template_context(options.chat_template_kwargs_json, tokens);
    for (const char* key :
         {"enable_thinking", "preserve_thinking", "reasoning_effort", "add_vision_id"}) {
        if (context.contains(key) && context[key].is_null()) context.erase(key);
    }
    if (options.enable_thinking)
        models::frontend::merge_template_option(context, "enable_thinking",
                                                *options.enable_thinking);
    if (options.preserve_thinking)
        models::frontend::merge_template_option(context, "preserve_thinking",
                                                *options.preserve_thinking);
    if (options.reasoning_effort) {
        const auto name = reasoning_effort_name(*options.reasoning_effort);
        if (name.empty()) throw std::invalid_argument("invalid reasoning effort");
        models::frontend::merge_template_option(context, "reasoning_effort", name);
    }
    if (options.add_vision_id)
        models::frontend::merge_template_option(context, "add_vision_id", true);

    for (const char* key : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
        if (context.contains(key) && !context[key].is_boolean())
            throw std::invalid_argument(std::string(key) + " must be a boolean");
    }
    if (context.value("add_vision_id", false))
        throw std::invalid_argument("MuseGlimmer does not support add_vision_id");

    const bool enabled =
        context.value("enable_thinking", options.defaults.enable_thinking.value_or(true));
    const bool preserve =
        context.value("preserve_thinking", options.defaults.preserve_thinking.value_or(true));
    const auto effort = context.value("reasoning_effort", std::string("xhigh"));
    if (effort == "none") {
        if (context.value("enable_thinking", false))
            throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                               "reasoning_effort conflicts with enable_thinking",
                               "reasoning_effort");
    } else if (effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh") {
        throw std::invalid_argument("Muse Glimmer supports low, medium, high and xhigh reasoning");
    } else if (context.contains("reasoning_effort") && !context.value("enable_thinking", true)) {
        throw RequestError(RequestErrorKind::ConflictingPromptOptions,
                           "reasoning_effort conflicts with enable_thinking", "reasoning_effort");
    }
    const bool thinking_enabled =
        effort != "none" && (enabled || options.reasoning_effort.has_value());
    if (!thinking_enabled) {
        // Keep the trained tool prompt. A zero-strength header with the self
        // recipient removed can suppress the model's automatic lookups.
        context["reasoning_effort"] = options.tool_jsons.empty() ? "none" : "medium";
    }
    context.update(tokens);
    return {std::move(context), thinking_enabled, preserve};
}

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool has_media(const ChatMessage& message) {
    return std::any_of(message.parts.begin(), message.parts.end(),
                       [](const auto& part) { return part.kind == MessagePartKind::Media; });
}

struct TemplateInput {
    Json context;
    std::vector<text::TemplateInputRegion> regions;
    std::vector<MessageSources> messages;
    std::vector<std::uint32_t> tools;

    struct MediaSource {
        std::size_t message = 0;
        std::size_t part    = 0;
        MediaKind kind      = MediaKind::Image;
    };

    std::vector<MediaSource> media;

    std::uint32_t tag(std::string pointer) {
        const auto id = static_cast<std::uint32_t>(regions.size() + 1);
        regions.push_back({std::move(pointer), id});
        return id;
    }

    void append_message(const ChatMessage& message, bool keep_reasoning) {
        const bool media_present = has_media(message);
        if (message.role != ChatRole::Assistant &&
            (!message.reasoning_content.empty() || !message.tool_calls.empty()))
            throw std::invalid_argument("reasoning and tool calls require an assistant message");
        if (message.role != ChatRole::Tool &&
            (!message.tool_call_id.empty() || message.tool_result_is_error))
            throw std::invalid_argument("tool result fields require a tool message");
        if ((message.role == ChatRole::System || message.role == ChatRole::Developer ||
             message.role == ChatRole::Assistant) &&
            media_present)
            throw std::invalid_argument(
                "MuseGlimmer supports image and video only in user and tool messages");

        const auto pointer = "/messages/" + std::to_string(messages.size());
        Json value{{"role", role_name(message.role)}};
        MessageSources sources;
        sources.parts.resize(message.parts.size());

        if (!media_present) {
            std::string content;
            const auto id = tag(pointer + "/content");
            for (std::size_t i = 0; i < message.parts.size(); ++i) {
                const auto& part = message.parts[i];
                if (part.kind != MessagePartKind::Text)
                    throw std::invalid_argument("invalid message part kind");
                const auto begin = content.size();
                content += part.text;
                sources.parts[i] = TextSource{id, {begin, content.size()}};
            }
            sources.content  = TextSource{id, {0, content.size()}};
            value["content"] = std::move(content);
        } else {
            value["content"] = Json::array();
            for (std::size_t i = 0; i < message.parts.size(); ++i) {
                const auto& part = message.parts[i];
                const auto item  = pointer + "/content/" + std::to_string(value["content"].size());
                switch (part.kind) {
                case MessagePartKind::Text: {
                    const auto id = tag(item + "/text");
                    value["content"].push_back({{"type", "text"}, {"text", part.text}});
                    sources.parts[i] = TextSource{id, {0, part.text.size()}};
                    break;
                }
                case MessagePartKind::Media: {
                    if (part.media.kind != MediaKind::Image &&
                        part.media.kind != MediaKind::Video) {
                        throw RequestError(RequestErrorKind::InvalidMedia,
                                           "MuseGlimmer supports images and videos");
                    }
                    this->media.push_back({messages.size(), i, part.media.kind});
                    value["content"].push_back(
                        {{"type", part.media.kind == MediaKind::Image ? "image" : "video"}});
                    break;
                }
                default:
                    throw std::invalid_argument("invalid message part kind");
                }
            }
        }

        if (message.role == ChatRole::Assistant && keep_reasoning &&
            !message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
            sources.reasoning          = {tag(pointer + "/reasoning_content"),
                                          {0, message.reasoning_content.size()}};
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (std::size_t j = 0; j < message.tool_calls.size(); ++j) {
                const auto& call = message.tool_calls[j];
                auto arguments   = models::frontend::parse_tool_history_arguments(
                    call.arguments_json, call.name, messages.size(), j);
                sources.tool_calls.push_back(
                    tag(pointer + "/tool_calls/" + std::to_string(value["tool_calls"].size())));
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function", {{"name", call.name}, {"arguments", std::move(arguments)}}}});
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        context["messages"].push_back(std::move(value));
        messages.push_back(std::move(sources));
    }
};

bool ends_with_control(const text::TemplateOutput& output, std::string_view marker) {
    if (output.text.size() < marker.size()) return false;
    const std::size_t pos = output.text.size() - marker.size();
    return std::string_view(output.text).substr(pos) == marker &&
           !text::overlaps(output.literal_spans, pos, output.text.size());
}

void truncate(text::TemplateOutput& output, std::size_t end) {
    output.text.resize(end);
    std::erase_if(output.regions, [&](const auto& region) { return region.begin > end; });
    for (auto& region : output.regions) region.end = std::min(region.end, end);
    std::erase_if(output.literal_spans, [&](auto span) { return span.begin >= end; });
    if (!output.literal_spans.empty())
        output.literal_spans.back().end = std::min(output.literal_spans.back().end, end);
    std::erase_if(output.boundary_mappings,
                  [&](const auto& mapping) { return mapping.offset > end; });
}

void replace_all(std::string& source, std::string_view from, std::string_view to) {
    for (std::size_t at = 0; (at = source.find(from, at)) != std::string::npos; at += to.size())
        source.replace(at, from.size(), to);
}

// Input text is escaped by the publisher's template, so only the template can
// emit these separators. Map complete messages to their final emitted block.
void locate_boundaries(const RenderedChat& result, std::span<const ChatMessage> messages,
                       std::span<const PromptCacheMarker> markers, PromptBoundaries& bounds,
                       std::size_t generation_begin, bool continuation) {
    const auto& out = result.output;
    std::vector<std::size_t> starts;
    for (auto at = out.text.find(kStart); at < generation_begin;
         at      = out.text.find(kStart, at + kStart.size()))
        if (!text::overlaps(out.literal_spans, at, at + kStart.size())) starts.push_back(at);
    starts.push_back(generation_begin);
    const bool instructions =
        messages.front().role == ChatRole::System || messages.front().role == ChatRole::Developer;
    // Cache the leading system block only when it carries caller instructions or tool defs;
    // bare user-only prompts should not split prefill on the boilerplate header.
    if (starts.size() > 1 && (instructions || !result.tools.empty()))
        bounds.structural.push_back(starts[1]);
    std::size_t block = instructions ? 0 : 1;
    std::vector<std::optional<std::size_t>> ends(messages.size());
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& src      = result.messages[i];
        const bool reasoning = src.reasoning.tag != 0;
        const bool has_text  = src.content && src.content->bytes.end > 0;
        const std::size_t blocks =
            messages[i].role == ChatRole::Assistant
                ? std::size_t(reasoning) + src.tool_calls.size() +
                      std::size_t(has_text || (!reasoning && src.tool_calls.empty()))
                : 1;
        block += blocks;
        if (block < starts.size()) {
            ends[i] = starts[block];
            bounds.semantic.push_back(starts[block]);
        }
    }
    for (const auto& marker : markers) {
        std::optional<std::size_t> offset;
        const auto count = marker.after_message_count;
        if (marker.location == PromptCacheMarkerLocation::ToolBoundary) {
            const auto tools = marker.after_tool_count;
            if (tools && tools <= result.tools.size())
                if (const auto region =
                        models::frontend::unique_output_region(out, result.tools[tools - 1]))
                    offset = region->end;
        } else if (marker.location == PromptCacheMarkerLocation::LeadingInstructionBoundary) {
            if (instructions && result.messages.front().content)
                offset = models::frontend::source_boundary(
                    out, result.messages.front().content->tag, marker.leading_instruction_bytes);
        } else if (count && count <= messages.size()) {
            const auto& src  = result.messages[count - 1];
            const auto parts = marker.after_message_part_count;
            if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
                offset = ends[count - 1];
            } else if (marker.location == PromptCacheMarkerLocation::MessageContentBoundary &&
                       marker.after_tool_call_count &&
                       marker.after_tool_call_count <= src.tool_calls.size()) {
                if (const auto region = models::frontend::unique_output_region(
                        out, src.tool_calls[marker.after_tool_call_count - 1]))
                    offset = region->end;
            } else if (parts && parts <= src.parts.size()) {
                if (src.parts[parts - 1]) {
                    const auto& part = *src.parts[parts - 1];
                    offset = models::frontend::source_boundary(out, part.tag, part.bytes.end);
                } else {
                    const auto media = std::find_if(
                        result.media.begin(), result.media.end(), [&](const auto& item) {
                            return item.message == count - 1 && item.part == parts - 1;
                        });
                    if (media != result.media.end()) offset = media->bytes.end;
                }
            } else if (marker.reasoning_bytes && src.reasoning.tag) {
                offset = models::frontend::source_boundary(out, src.reasoning.tag,
                                                           marker.reasoning_bytes);
            }
        }
        bounds.markers.push_back(offset);
    }
    if (continuation && generation_begin)
        bounds.rewrite = RewriteByteSpec{models::frontend::RewriteCheckpointKind::ResponseReplay,
                                         generation_begin};
}
} // namespace

models::frontend::ChatTemplate load_template(const models::frontend::TextResources& resources,
                                             const std::filesystem::path& path) {
    std::string source(resources.chat_template_jinja);
    if (!path.empty()) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in || in.tellg() <= 0 || in.tellg() > 16 * 1024 * 1024)
            throw std::invalid_argument("invalid Muse Glimmer template override");
        source.resize(static_cast<std::size_t>(in.tellg()));
        in.seekg(0);
        if (!in.read(source.data(), source.size()))
            throw std::invalid_argument("cannot read Muse Glimmer template override");
    }
    // llama-jinja spells the boolean identity test "is false" and lacks
    // case-sensitive unique/sort. Compute only that list in the model frontend.
    auto program = source;
    replace_all(program, "is not sameas false", "is not false");
    replace_all(program, "is sameas false", "is false");
    replace_all(program, "rt.names | unique(case_sensitive=true) | sort(case_sensitive=true)",
                "muse_recipient_names");
    // Extend the built-in template for direct answers without tools. The four
    // trained levels keep the publisher's system message and recipient list.
    replace_all(program, "{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}",
                "{'none': 0, 'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}");
    replace_all(program, "{%- macro render_valid_recipients(tools) -%}",
                "{%- macro render_valid_recipients(tools, allow_self=true) -%}");
    replace_all(program, "{%- set rns.recipients = rns.recipients + ['\"self\"'] -%}",
                "{%- if allow_self -%}{%- set rns.recipients = rns.recipients + ['\"self\"'] -%}{%- endif -%}");
    replace_all(program, "{{- '- \"self\": private reasoning and tool planning.\\n' -}}",
                "{%- if allow_self -%}{{- '- \"self\": private reasoning and tool planning.\\n' -}}{%- endif -%}");
    replace_all(program, "render_valid_recipients(tools)",
                "render_valid_recipients(tools, reasoning_effort != 'none')");
    auto adapted                = resources;
    adapted.chat_template_jinja = program;
    auto result                 = models::frontend::load_chat_template(adapted, {});
    result.source               = std::move(source);
    return result;
}

RenderedChat CompiledChatTemplate::render(std::span<const ChatMessage> messages,
                                          const PromptOptions& options,
                                          const PreparationControl& control) const {
    return render_impl(messages, options, {}, nullptr, control);
}

RenderedChat CompiledChatTemplate::render(std::span<const ChatMessage> messages,
                                          const PromptOptions& options,
                                          std::span<const PromptCacheMarker> markers,
                                          PromptBoundaries& boundaries,
                                          const PreparationControl& control) const {
    return render_impl(messages, options, markers, &boundaries, control);
}

RenderedChat CompiledChatTemplate::render_impl(std::span<const ChatMessage> messages,
                                               const PromptOptions& options,
                                               std::span<const PromptCacheMarker> markers,
                                               PromptBoundaries* boundaries,
                                               const PreparationControl& control) const {
    models::frontend::check_preparation_control(control, "MuseGlimmer chat template");
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");

    bool continuation = false;
    switch (options.continuation) {
    case PromptContinuationMode::NewAssistantTurn:
        break;
    case PromptContinuationMode::ContinueFinalAssistant:
        continuation = true;
        if (messages.back().role != ChatRole::Assistant || has_media(messages.back()) ||
            !messages.back().tool_calls.empty()) {
            throw RequestError(
                RequestErrorKind::UnsupportedPromptContinuation,
                "MuseGlimmer continuation requires a final text-only assistant message");
        }
        break;
    default:
        throw std::invalid_argument("invalid prompt continuation mode");
    }

    auto params           = template_parameters(options, compiled_.special_tokens);
    std::size_t last_user = 0;
    bool saw_user         = false;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == ChatRole::User) {
            last_user = i;
            saw_user  = true;
        }
    }

    TemplateInput input{.context = std::move(params.context)};
    input.context["messages"]               = Json::array();
    input.context["add_generation_prompt"]  = !continuation;
    input.context["continue_final_message"] = continuation;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const bool keep_reasoning = params.preserve_thinking || !saw_user || i > last_user;
        input.append_message(messages[i], keep_reasoning);
    }

    if (!options.tool_jsons.empty()) {
        input.context["tools"] = Json::array();
        for (const auto& source : options.tool_jsons) {
            auto tool = Json::parse(source);
            if (!tool.is_object())
                throw std::invalid_argument("tool declaration must be a JSON object");
            input.tools.push_back(input.tag("/tools/" + std::to_string(input.tools.size())));
            input.context["tools"].push_back(std::move(tool));
        }
    }

    std::set<std::string> recipients;
    bool loose = false;
    if (input.context.contains("tools")) {
        for (const auto& tool : input.context.at("tools")) {
            if (tool.value("type", "") == "namespace")
                recipients.insert(tool.at("name").get<std::string>() + ".*");
            else if (!loose) {
                const auto& fn = tool.contains("function") ? tool.at("function") : tool;
                recipients.insert("[func_name] (e.g., " + fn.at("name").get<std::string>() + ")");
                loose = true;
            }
        }
    }
    input.context["muse_recipient_names"] = recipients;
    std::vector<std::string> controls;
    for (const auto& item : compiled_.special_tokens.items()) controls.push_back(item.key());
    const text::TemplateRenderOptions execution{
        .checkpoint =
            [&] { models::frontend::check_preparation_control(control, "Muse Glimmer template"); },
        .regions           = input.regions,
        .control_variables = controls};
    RenderedChat result{.output           = compiled_.program.render(input.context, execution),
                        .messages         = std::move(input.messages),
                        .tools            = std::move(input.tools),
                        .initial_block    = InitialBlock::MessageHeader,
                        .thinking_enabled = params.thinking_enabled};
    auto& output       = result.output;
    result.new_turn    = !continuation;
    std::size_t cursor = 0;
    for (const auto& media : input.media) {
        const auto token =
            media.kind == MediaKind::Image ? std::string_view(image_token_) : kVideoToken;
        const auto at = output.text.find(token, cursor);
        if (at == std::string::npos || text::overlaps(output.literal_spans, at, at + token.size()))
            throw std::invalid_argument("Muse Glimmer template lost a media placeholder");
        cursor = at + token.size();
        result.media.push_back({media.message, media.part, media.kind, {at, cursor}});
    }
    const auto generation_begin = output.text.rfind("<|start|>assistant");
    if (generation_begin == std::string::npos)
        throw std::invalid_argument("missing Muse Glimmer assistant generation header");
    if (continuation) {
        if (!ends_with_control(output, kEndTurn))
            throw RequestError(RequestErrorKind::UnsupportedPromptContinuation,
                               "expected a completed Muse Glimmer user-directed reply");
        truncate(output, output.text.size() - kEndTurn.size());
        const auto content = output.text.find(kMessage, generation_begin);
        if (content == std::string::npos)
            throw std::invalid_argument("missing Muse Glimmer continuation body");
        result.continuation_content = output.text.substr(content + kMessage.size());
        result.initial_block        = InitialBlock::Text;
        result.thinking_enabled     = false;
    } else if (!params.thinking_enabled) {
        if (options.tool_jsons.empty()) {
            output.text += " to=user<|message|>";
            result.initial_block = InitialBlock::Text;
        } else {
            // Finish an empty private block in the prompt so the model can still
            // select either a tool or the user. The grammar forbids generated
            // reasoning, and the block is never part of the generated response.
            output.text += " to=self<|message|><|eom|><|start|>assistant";
        }
    }
    if (boundaries)
        locate_boundaries(result, messages, markers, *boundaries, generation_begin, continuation);
    return result;
}

} // namespace ninfer::models::muse_glimmer

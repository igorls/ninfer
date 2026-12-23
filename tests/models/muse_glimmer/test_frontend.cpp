#include "models/muse_glimmer/frontend/block_decoder.h"
#include "models/muse_glimmer/frontend/chat_template.h"
#include "models/muse_glimmer/frontend/frontend.h"
#include "models/muse_glimmer/frontend/prepared_prompt.h"
#include "models/muse_glimmer/frontend/processor.h"
#include "models/muse_glimmer/frontend/resources.h"
#include "models/muse_glimmer/prefix_identity.h"
#include "models/muse_glimmer/vision/control.h"
#include "models/muse_glimmer/frontend/tool_contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::muse_glimmer;
namespace common = ninfer::models::frontend;

constexpr FramingTokens framing{200022, 200023, 200007, 200008};

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

auto tools() {
    const std::array<std::string, 1> json{
        R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object","$defs":{"label":{"type":"string"}},"properties":{"str":{"type":"string"},"id&code":{"$ref":"#/$defs/label"},"n":{"type":"number"},"data":{"type":"array"}}}}})"};
    return build_tool_call_output_contract(json);
}

void recipient_preview() {
    MessageDecoder decoder(framing, InitialBlock::MessageHeader, tools(), 64, false, true);
    decoder.begin_preview();
    (void)decoder.preview_token(5, " to=self", false, false);
    check(decoder.preview_token(framing.message, kMessage, true, false).in_reasoning_after,
          "self header did not enter reasoning");
    auto think = decoder.preview_token(10, "thinking", false, false);
    check(think.count_reasoning_token && think.events.size() == 1 &&
              std::get<OutputDelta>(think.events[0]).channel == OutputChannel::Reasoning,
          "reasoning delta was exposed as text");
    decoder.commit_preview();

    decoder.begin_preview();
    (void)decoder.preview_token(framing.end_message, kEndMessage, true, false);
    (void)decoder.preview_token(framing.start, kStart, true, false);
    (void)decoder.preview_token(12, "assistant to=lookup", false, false);
    auto tool = decoder.preview_token(framing.message, kMessage, true, false);
    check(std::get<ToolCallStart>(tool.events.at(0)).name == "lookup", "wrong tool start");
    decoder.discard_preview();
    check(decoder.in_reasoning() && !decoder.diagnostics().marker_seen, "preview leaked state");

    decoder.begin_preview();
    (void)decoder.preview_token(framing.end_message, kEndMessage, true, true);
    (void)decoder.preview_token(framing.start, kStart, true, true);
    (void)decoder.preview_token(13, "assistant to=user", false, true);
    (void)decoder.preview_token(framing.message, kMessage, true, true);
    check(decoder.preview_token(14, "\xe2", false, false).events.empty(), "split UTF-8 leaked");
    decoder.commit_preview();
    decoder.begin_preview();
    auto result      = decoder.preview_token(15, "\x82\xac", false, false);
    const auto& text = std::get<OutputDelta>(result.events.at(0));
    check(text.channel == OutputChannel::Content && text.text == "\xe2\x82\xac",
          "UTF-8 across previews did not reassemble");
    (void)decoder.preview_token(framing.end_turn, kEndTurn, true, false);
    (void)decoder.preview_finish(FinishReason::StopToken);
    decoder.commit_preview();
    check(!decoder.in_reasoning() && decoder.take_tool_calls().empty() && !decoder.error(),
          "rejected tool call was published");
}

void tool_call(bool malformed) {
    MessageDecoder decoder(framing, InitialBlock::MessageHeader, tools(), 64, false, true);
    decoder.begin_preview();
    (void)decoder.preview_token(1, " to=lookup", false, false);
    (void)decoder.preview_token(framing.message, kMessage, true, false);
    std::string body = R"(<atem:function_calls>
<atem:invoke name="lookup">
<atem:parameter name="str"> 123
  </atem:parameter>
<atem:parameter name="id&amp;code">123</atem:parameter>
<atem:parameter name="n">123</atem:parameter>
<atem:parameter name="data">[true,null,3]</atem:parameter>
</atem:invoke>
</atem:function_calls>)";
    if (malformed) body.replace(body.find("lookup"), 6, "other");
    for (char c : body)
        check(decoder.preview_token(10, {&c, 1}, false, false).events.empty(),
              "tool markup leaked into text stream");
    auto end = decoder.preview_token(framing.end_turn, kEndTurn, true, false);
    decoder.commit_preview();
    auto calls = decoder.take_tool_calls();
    check(calls.size() == 1 && decoder.error().has_value() == malformed,
          "invalid invoke name was accepted or valid name rejected");
    if (malformed) {
        check(calls[0].status == ToolCallStatus::Incomplete, "malformed call was completed");
        return;
    }
    const auto args = nlohmann::json::parse(calls[0].arguments_json);
    check(args == nlohmann::json::parse(
                      R"({"str":" 123\n  ","id&code":"123","n":123,"data":[true,null,3]})"),
          "typed ATEM parameters were not preserved");
    check(end.events.size() == 2 &&
              std::get<ToolCallEnd>(end.events.back()).status == ToolCallStatus::Complete &&
              decoder.diagnostics().structured_call_count == 1,
          "call did not close once");
}

void vision_window() {
    constexpr int width = 34, height = 4, patches = width * height;
    vision::ExecutionInput input{};
    auto& cfg               = input.config;
    cfg.native_patch_size   = 14;
    cfg.merge_size          = 2;
    cfg.temporal_patch_size = 2;
    cfg.posemb_grid_size    = 32;
    auto& item              = input.items.emplace_back();
    item.modality           = common::Modality::Video;
    item.grid               = {2, height, width};
    item.patch_count        = 2 * patches;
    item.token_spans        = {{5, patches / 4}, {55, patches / 4}};
    auto payload            = std::make_shared<common::PreparedMediaPayload>();
    payload->patch_elements = item.patch_count * cfg.patch_width();
    payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
    for (int i = 0; i < 2 * patches; ++i)
        payload->patches[i * cfg.patch_width()] = static_cast<std::uint16_t>(i);
    input.payloads.push_back(payload);
    models::vision::WindowPlan plan;
    plan.units       = vision::units(input.items, cfg);
    plan.placements  = {{0, 0, 0}, {1, 0, patches / 4}};
    plan.features    = patches / 2;
    const auto batch = vision::prepare_batch(input, plan);
    check(batch.cu_seqlens == std::vector<int>{0, patches, 2 * patches} &&
              batch.window_seqlens == std::vector<int>{0, 128, patches, patches + 128, 2 * patches},
          "mixed-size windows crossed a temporal boundary");
    std::vector<int> packed;
    for (const auto row : batch.patches)
        for (std::size_t offset = 0; offset < row.size(); offset += cfg.patch_width())
            packed.push_back(row[offset]);
    for (int frame = 0; frame < 2; ++frame)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const int cell  = (frame * height / 2 + y / 2) * width / 2 + x / 2;
                const int index = batch.pool_rows.at(cell * 4 + 2 * (y % 2) + x % 2);
                check(packed.at(index) == frame * patches + y * width + x &&
                          batch.positions.at(2 * index) == x + 1 &&
                          batch.positions.at(2 * index + 1) == y + 1,
                      "window layout failed to reconstruct raster coordinates");
            }
}

void media_expansion() {
    RenderedChat chat;
    chat.output.text = "x<|patch|>y<|video|>z";
    chat.media       = {{0, 0, MediaKind::Image, {1, 10}}, {0, 1, MediaKind::Video, {11, 20}}};
    PromptBoundaries boundaries;
    boundaries.semantic = {1, 10, 11, 20, 21};
    std::array<common::VisionItem, 2> items{};
    items[0].grid       = {1, 2, 4};
    items[1].modality   = common::Modality::Video;
    items[1].grid       = {2, 2, 2};
    items[1].timestamps = {0.25, 2.0};
    auto pads           = expand_media(chat, boundaries, items, 2, kDefaultImagePadToken);
    const auto& text    = chat.output.text;
    check(text == "x<|image_start|><|patch|><|patch|><|image_end|>y<|vid_start|>Time: 0.2s"
                  "<|video|><|vid_frame_separator|>Time: 2.0s<|video|><|vid_end|>z",
          "incorrect image or temporal-pair framing");
    check(pads.at(0).size() == 1 && pads.at(1).size() == 2, "wrong number of feature spans");
    for (const auto& span : pads.at(1))
        check(text.substr(span.begin, span.end - span.begin) == kVideoToken,
              "video feature span includes framing");
    check(boundaries.semantic.at(1) == text.find('y') && boundaries.semantic.back() == text.size(),
          "media expansion disturbed boundaries");
}

void thinking_disabled_and_boundaries() {
    constexpr std::string_view kSnippet = R"({%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}
{%- endif -%}
{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=[]) -%}
    {{- 'Use the appropriate recipient for each message:\n\n' -}}
    {%- set rns.recipients = rns.recipients + ['"self"'] -%}
    {{- '- "self": private reasoning and tool planning.\n' -}}
    {%- if tools -%}
        {%- set rt = namespace(first=none, names=[]) -%}
        {%- for tool in tools -%}
            {%- set rt.first = (tool.function if tool.function is defined else tool).name -%}
            {%- set rt.names = rt.names + ['[func_name] (e.g., ' ~ rt.first ~ ')'] -%}
        {%- endfor -%}
        {%- for name in rt.names | unique(case_sensitive=true) | sort(case_sensitive=true) -%}
            {%- set rns.recipients = rns.recipients + ['"' ~ name ~ '"'] -%}
        {%- endfor -%}
    {%- endif -%}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}
{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = messages[0]['content'] -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['Base header']) -%}
{%- if ns.instructions -%}{%- set sys.parts = sys.parts + [ns.instructions] -%}{%- endif -%}
{%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
{%- for message in ns.rest -%}
    {{- '<|start|>' ~ message['role'] ~ '<|message|>' ~ message['content'] ~ '<|eot|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%})";

    common::TextResources resources;
    resources.tokenizer_config_json = R"({"bos_token":"<|bos|>"})";
    resources.chat_template_jinja   = kSnippet;
    CompiledChatTemplate chat(load_template(resources, {}), std::string(kDefaultImagePadToken));

    const std::array<ChatMessage, 1> user_msg{
        {{.role = ChatRole::User, .parts = {{.text = "Hello"}}}}};
    const std::array<ChatMessage, 2> sys_user_msg{
        {{.role = ChatRole::System, .parts = {{.text = "Be concise."}}},
        {.role = ChatRole::User, .parts = {{.text = "Hello"}}}}};

    // 1. Default (thinking enabled): Reasoning strength: 512., "self" listed, MessageHeader.
    {
        PromptOptions opts;
        PromptBoundaries bounds;
        const auto rendered = chat.render(user_msg, opts, {}, bounds);
        check(rendered.thinking_enabled && rendered.initial_block == InitialBlock::MessageHeader,
              "default render changed thinking mode");
        check(rendered.output.text.find("Reasoning strength: 512.") != std::string::npos &&
                  rendered.output.text.find("\"self\"") != std::string::npos,
              "default render lost Reasoning strength: 512 or self recipient");
        check(rendered.output.text.ends_with("<|start|>assistant"),
              "default render did not end at assistant header");
        check(bounds.structural.empty() && !bounds.rewrite.has_value(),
              "bare user prompt emitted unnecessary structural or rewrite boundary");
    }

    // 2. enable_thinking = false without tools: strength 0, no "self", direct to=user<|message|>.
    {
        PromptOptions opts;
        opts.enable_thinking = false;
        PromptBoundaries bounds;
        const auto rendered = chat.render(user_msg, opts, {}, bounds);
        check(!rendered.thinking_enabled && rendered.initial_block == InitialBlock::Text,
              "enable_thinking=false did not select direct text block");
        check(rendered.output.text.find("Reasoning strength: 0.") != std::string::npos &&
                  rendered.output.text.find("\"self\"") == std::string::npos,
              "enable_thinking=false leaked strength 512 or self recipient");
        check(rendered.output.text.ends_with(" to=user<|message|>"),
              "enable_thinking=false missing direct user header");
        check(bounds.structural.empty() && !bounds.rewrite.has_value(),
              "bare non-thinking prompt emitted unnecessary structural or rewrite boundary");
    }

    // A completed empty private block leaves tool selection open with thinking off.
    {
        PromptOptions opts;
        opts.reasoning_effort = ReasoningEffort::None;
        opts.tool_jsons.emplace_back(
            R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})");
        PromptBoundaries bounds;
        const auto rendered = chat.render(user_msg, opts, {}, bounds);
        check(!rendered.thinking_enabled && rendered.initial_block == InitialBlock::MessageHeader,
              "tools + reasoning_effort=none did not keep MessageHeader");
        check(rendered.output.text.find("Reasoning strength: 32.") != std::string::npos &&
                  rendered.output.text.find("\"self\"") != std::string::npos &&
                  rendered.output.text.ends_with(
                      "<|start|>assistant to=self<|message|><|eom|><|start|>assistant"),
              "disabled tool prompt lost the empty private block or trained recipients");
        opts.reasoning_effort.reset();
        opts.enable_thinking = false;
        PromptBoundaries alternate;
        const auto disabled = chat.render(user_msg, opts, {}, alternate);
        check(!disabled.thinking_enabled && disabled.output.text == rendered.output.text,
              "disabled tool prompt depends on the spelling of the thinking option");
        check(!bounds.structural.empty(),
              "tool prompt dropped leading structural boundary");
    }

    // 4. Explicit system message keeps structural boundary.
    {
        PromptOptions opts;
        PromptBoundaries bounds;
        const auto rendered = chat.render(sys_user_msg, opts, {}, bounds);
        check(rendered.thinking_enabled && !bounds.structural.empty(),
              "system-prompt request dropped leading structural boundary");
    }
}

std::uint32_t png_crc32(const std::uint8_t* data, std::size_t len) {
    std::uint32_t crc = 0xffffffffU;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1U) ^ (0xedb88320U & -(crc & 1U));
    }
    return ~crc;
}

void png_push_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xffU));
    out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xffU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xffU));
    out.push_back(static_cast<std::uint8_t>(v & 0xffU));
}

void png_push_chunk(std::vector<std::uint8_t>& png, const char type[4],
                    const std::vector<std::uint8_t>& data) {
    png_push_be32(png, static_cast<std::uint32_t>(data.size()));
    const std::size_t crc_start = png.size();
    png.insert(png.end(), type, type + 4);
    png.insert(png.end(), data.begin(), data.end());
    png_push_be32(png, png_crc32(png.data() + crc_start, png.size() - crc_start));
}

std::vector<std::uint8_t> make_solid_rgb_png(int width, int height, std::uint8_t r,
                                             std::uint8_t g, std::uint8_t b) {
    std::vector<std::uint8_t> raw;
    raw.reserve(static_cast<std::size_t>(height) * (1U + static_cast<std::size_t>(width) * 3U));
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);
        for (int x = 0; x < width; ++x) {
            raw.push_back(r);
            raw.push_back(g);
            raw.push_back(b);
        }
    }
    std::vector<std::uint8_t> zlib = {0x78, 0x01, 0x01};
    const auto len16               = static_cast<std::uint16_t>(raw.size());
    const auto nlen16              = static_cast<std::uint16_t>(~len16);
    zlib.push_back(static_cast<std::uint8_t>(len16 & 0xffU));
    zlib.push_back(static_cast<std::uint8_t>(len16 >> 8U));
    zlib.push_back(static_cast<std::uint8_t>(nlen16 & 0xffU));
    zlib.push_back(static_cast<std::uint8_t>(nlen16 >> 8U));
    zlib.insert(zlib.end(), raw.begin(), raw.end());
    std::uint32_t s1 = 1, s2 = 0;
    for (const std::uint8_t byte : raw) {
        s1 = (s1 + byte) % 65521U;
        s2 = (s2 + s1) % 65521U;
    }
    png_push_be32(zlib, (s2 << 16U) | s1);

    std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    std::vector<std::uint8_t> ihdr;
    png_push_be32(ihdr, static_cast<std::uint32_t>(width));
    png_push_be32(ihdr, static_cast<std::uint32_t>(height));
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
    png_push_chunk(png, "IHDR", ihdr);
    png_push_chunk(png, "IDAT", zlib);
    png_push_chunk(png, "IEND", {});
    return png;
}

struct SyntheticFrontendFixture {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    FrontendResources resources;

    SyntheticFrontendFixture() {
        using Json = nlohmann::ordered_json;
        std::array<int, 256> byte_to_cp{};
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
                byte_to_cp[b] = b;
            else
                byte_to_cp[b] = 256 + extra++;
        }
        const auto utf8_cp = [](int cp) {
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
            }
            return s;
        };
        const auto nl_sym  = utf8_cp(byte_to_cp['\n']);
        const auto dot_sym = utf8_cp(byte_to_cp['.']);

        Json vocab = Json::object();
        for (int b = 0; b < 256; ++b) vocab[utf8_cp(byte_to_cp[b])] = b;
        // Reproduce Muse Glimmer's o200k merged punctuation-newline tokens: ".\n" and ".\n\n".
        const std::string dot_nl  = dot_sym + nl_sym;
        const std::string dot_nl2 = dot_nl + nl_sym;
        int next_id               = 256;
        vocab[dot_nl]             = next_id++;
        vocab[dot_nl2]            = next_id++;

        const std::vector<std::string> specials = {
            "<|bos|>",        "<|start|>",       "<|message|>",   "<|eom|>",
            "<|eot|>",        "<|image_start|>", "<|patch|>",     "<|image_end|>",
            "<|vid_start|>",  "<|video|>",       "<|vid_end|>",   "<|vid_frame_separator|>",
            "<|endoftext|>",
        };
        Json added         = Json::array();
        Json added_decoder = Json::object();
        int eot_id         = -1;
        for (const auto& sp : specials) {
            if (sp == "<|eot|>") eot_id = next_id;
            added.push_back({{"id", next_id},
                             {"content", sp},
                             {"single_word", false},
                             {"lstrip", false},
                             {"rstrip", false},
                             {"normalized", false},
                             {"special", true}});
            added_decoder[std::to_string(next_id)] = {
                {"content", sp}, {"single_word", false}, {"lstrip", false},
                {"rstrip", false}, {"normalized", false}, {"special", true}};
            ++next_id;
        }

        Json tok = {
            {"version", "1.0"},
            {"added_tokens", added},
            {"normalizer", nullptr},
            {"pre_tokenizer",
             {{"type", "Sequence"},
              {"pretokenizers",
               Json::array(
                   {{{"type", "Split"},
                     {"pattern",
                      {{"Regex",
                        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
                        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
                        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|"
                        "\\s+(?!\\S)|\\s+"}}},
                     {"behavior", "Isolated"},
                     {"invert", false}},
                    {{"type", "ByteLevel"},
                     {"add_prefix_space", false},
                     {"trim_offsets", false},
                     {"use_regex", false}}})}}},
            {"post_processor", nullptr},
            {"decoder",
             {{"type", "ByteLevel"},
              {"add_prefix_space", false},
              {"trim_offsets", false},
              {"use_regex", false}}},
            {"model",
             {{"type", "BPE"},
              {"vocab", vocab},
              {"merges", Json::array({dot_sym + " " + nl_sym, dot_nl + " " + nl_sym})}}},
        };
        tokenizer_json        = tok.dump();
        tokenizer_config_json = Json{{"added_tokens_decoder", added_decoder},
                                     {"bos_token", "<|bos|>"},
                                     {"eos_token", "<|eot|>"},
                                     {"pad_token", "<|endoftext|>"}}
                                    .dump();
        generation_config_json = Json{{"eos_token_id", Json::array({eot_id})}}.dump();
        chat_template_jinja    = R"({%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=[]) -%}
    {{- 'Use the appropriate recipient for each message:\n\n' -}}
    {%- set rns.recipients = rns.recipients + ['"self"'] -%}
    {{- '- "self": private reasoning and tool planning.\n' -}}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}
{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = messages[0]['content'] -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['Base header']) -%}
{%- if ns.instructions -%}{%- set sys.parts = sys.parts + [ns.instructions] -%}{%- endif -%}
{%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
{%- for message in ns.rest -%}
    {{- '<|start|>' ~ message['role'] ~ '<|message|>' -}}
    {%- if message['content'] is string -%}
        {{- message['content'] -}}
    {%- else -%}
        {%- for part in message['content'] -%}
            {%- if part['type'] == 'text' -%}
                {{- part['text'] -}}
            {%- elif part['type'] == 'image' -%}
                {{- '<|patch|>' -}}
            {%- elif part['type'] == 'video' -%}
                {{- '<|video|>' -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {{- '<|eot|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%})";

        resources.text.tokenizer_json         = tokenizer_json;
        resources.text.tokenizer_config_json  = tokenizer_config_json;
        resources.text.chat_template_jinja    = chat_template_jinja;
        resources.text.generation_config_json = generation_config_json;
        parse_resources(resources, static_cast<std::uint32_t>(next_id));
        resources.processor = ProcessorConfig{};
    }
};

void media_and_bpe_merge_cache_boundaries() {
    SyntheticFrontendFixture fx;
    common::FrontendOptions opts;
    opts.max_context    = 4096;
    opts.vision_enabled = true;
    const auto frontend = make_frontend(fx.resources, opts);
    const auto png      = make_solid_rgb_png(28, 28, 220, 40, 40);

    const auto make_image_part = [&]() {
        MessagePart part;
        part.kind             = MessagePartKind::Media;
        part.media.kind       = MediaKind::Image;
        part.media.media_type = "image/png";
        part.media.bytes      = png;
        return part;
    };

    // 1. Media MessagePartBoundary (System One vision state: [Text, Image]) resolves past
    //    <|image_end|>, passes complete_input_frontier, and yields an identical prefix across
    //    sibling questions.
    {
        auto make_vision_input = [&](std::string question) {
            PromptInput input;
            input.options.enable_thinking = false;
            input.messages                = {
                {.role = ChatRole::System, .parts = {{.text = "You are an evaluation assistant"}}},
                {.role  = ChatRole::User,
                 .parts = {{.text = "State to evaluate:\n"}, make_image_part()}},
                {.role = ChatRole::User, .parts = {{.text = std::move(question)}}},
            };
            input.context_cache.allow_engine_automatic_shared_prefixes = false;
            input.context_cache.markers.push_back(PromptCacheMarker{
                .after_message_count      = 2,
                .kind                     = PromptCacheMarkerKind::SharedStablePrefix,
                .evidence                 = SharedCandidateEvidence::ExplicitBoundary,
                .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
                .after_message_part_count = 2,
            });
            return input;
        };

        const auto p1   = frontend.prepare(make_vision_input("Question A?"));
        const auto p2   = frontend.prepare(make_vision_input("Question B?"));
        const auto& d1  = PreparedPromptAccess::view(p1);
        const auto& d2  = PreparedPromptAccess::view(p2);
        check(d1.context_cache.opportunities.size() == 1 &&
                  d2.context_cache.opportunities.size() == 1,
              "Media MessagePartBoundary was dropped instead of producing a cache opportunity");
        const auto& o1 = d1.context_cache.opportunities[0];
        const auto& o2 = d2.context_cache.opportunities[0];
        check(o1.evidence == SharedCandidateEvidence::ExplicitBoundary &&
                  o1.frontier == o2.frontier && o1.frontier > 0,
              "Media MessagePartBoundary produced mismatched or zero frontier");
        check(complete_input_frontier(d1.prefix_view(), o1.frontier),
              "Media MessagePartBoundary frontier landed inside media token spans");
        check(frontend.token_bytes(d1.token_ids.at(o1.frontier - 1)) == "<|image_end|>" &&
                  frontend.token_bytes(d1.token_ids.at(o1.frontier)) == kEndTurn,
              "Media MessagePartBoundary did not resolve immediately after <|image_end|>");
        check(std::equal(d1.token_ids.begin(), d1.token_ids.begin() + o1.frontier,
                         d2.token_ids.begin()),
              "Sibling vision prompts diverged before Media MessagePartBoundary frontier");
    }

    // 2. Adjacent media parts [Image, Image] and trailing text [Text, Image, Text].
    {
        PromptInput input;
        input.options.enable_thinking = false;
        input.messages                = {
            {.role  = ChatRole::User,
             .parts = {make_image_part(), make_image_part(), {.text = "after"}}},
        };
        input.context_cache.allow_engine_automatic_shared_prefixes = false;
        input.context_cache.markers                                = {
            PromptCacheMarker{
                .after_message_count      = 1,
                .kind                     = PromptCacheMarkerKind::SharedStablePrefix,
                .evidence                 = SharedCandidateEvidence::ExplicitBoundary,
                .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
                .after_message_part_count = 1,
            },
            PromptCacheMarker{
                .after_message_count      = 1,
                .kind                     = PromptCacheMarkerKind::SharedStablePrefix,
                .evidence                 = SharedCandidateEvidence::ExplicitBoundary,
                .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
                .after_message_part_count = 3,
            },
        };
        const auto prepared = frontend.prepare(std::move(input));
        const auto& data    = PreparedPromptAccess::view(prepared);
        check(data.context_cache.opportunities.size() == 2,
              "Adjacent media and trailing text MessagePartBoundaries did not both resolve");
        const auto f_img1 = data.context_cache.opportunities[0].frontier;
        const auto f_txt  = data.context_cache.opportunities[1].frontier;
        check(f_img1 < f_txt && complete_input_frontier(data.prefix_view(), f_img1) &&
                  complete_input_frontier(data.prefix_view(), f_txt),
              "Adjacent media boundary was unordered or split a media span");
        check(frontend.token_bytes(data.token_ids.at(f_img1 - 1)) == "<|image_end|>" &&
                  frontend.token_bytes(data.token_ids.at(f_img1)) == "<|image_start|>",
              "First adjacent image boundary did not land between <|image_end|> and <|image_start|>");
    }

    // 3. Video MessagePartBoundary maps through chat.render() + expand_media() past <|vid_end|>.
    {
        CompiledChatTemplate chat(load_template(fx.resources.text, {}),
                                  std::string(kDefaultImagePadToken));
        MessagePart video_part;
        video_part.kind       = MessagePartKind::Media;
        video_part.media.kind = MediaKind::Video;
        const std::array<ChatMessage, 1> msgs{
            {{.role = ChatRole::User, .parts = {{.text = "Clip:\n"}, video_part}}}};
        const std::array<PromptCacheMarker, 1> markers{{
            {.after_message_count      = 1,
             .kind                     = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence                 = SharedCandidateEvidence::ExplicitBoundary,
             .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
             .after_message_part_count = 2},
        }};
        PromptBoundaries bounds;
        auto rendered = chat.render(msgs, {.enable_thinking = false}, markers, bounds);
        check(bounds.markers.size() == 1 && bounds.markers[0].has_value(),
              "Video MessagePartBoundary was dropped by chat template render");
        std::array<common::VisionItem, 1> items{};
        items[0].modality   = common::Modality::Video;
        items[0].grid       = {2, 2, 2};
        items[0].timestamps = {0.25, 1.5};
        (void)expand_media(rendered, bounds, items, 2, kDefaultImagePadToken);
        const auto pos = *bounds.markers[0];
        check(pos <= rendered.output.text.size() &&
                  std::string_view(rendered.output.text).substr(0, pos).ends_with("<|vid_end|>") &&
                  std::string_view(rendered.output.text).substr(pos).starts_with(kEndTurn),
              "Video MessagePartBoundary was not remapped immediately after <|vid_end|>");
    }

    // 4. o200k BPE merge across LeadingInstructionBoundary (".\n\n" merged into one token):
    //    exact_frontier is nullopt, so Frontend::prepare falls back to stable_frontier (> 0).
    {
        const std::string sys_text = "Policy rule. Status: approved.";
        const std::array<std::size_t, 1> probe_bounds{sys_text.size()};
        const auto probe = fx.resources.text.tokenizer->encode_with_boundaries(
            sys_text + "\n\nReasoning strength: 0.", probe_bounds);
        check(!probe.boundaries.at(0).exact_frontier.has_value() &&
                  probe.boundaries.at(0).stable_frontier > 0,
              "synthetic o200k fixture failed to reproduce merged '.\\n\\n' BPE token");

        auto make_score_input = [&](std::string candidate) {
            PromptInput input;
            input.options.enable_thinking = false;
            input.messages                = {
                {.role = ChatRole::System, .parts = {{.text = sys_text}}},
                {.role = ChatRole::User, .parts = {{.text = std::move(candidate)}}},
            };
            input.context_cache.allow_engine_automatic_shared_prefixes = false;
            input.context_cache.markers.push_back(PromptCacheMarker{
                .kind                      = PromptCacheMarkerKind::SharedStablePrefix,
                .evidence                  = SharedCandidateEvidence::ExplicitBoundary,
                .location                  = PromptCacheMarkerLocation::LeadingInstructionBoundary,
                .leading_instruction_bytes = static_cast<std::uint32_t>(sys_text.size()),
            });
            return input;
        };

        const auto s1  = frontend.prepare(make_score_input("Candidate alpha"));
        const auto s2  = frontend.prepare(make_score_input("Candidate beta"));
        const auto& d1 = PreparedPromptAccess::view(s1);
        const auto& d2 = PreparedPromptAccess::view(s2);
        check(d1.context_cache.opportunities.size() == 1 &&
                  d2.context_cache.opportunities.size() == 1,
              "Merged o200k LeadingInstructionBoundary was silently dropped");
        const auto f1 = d1.context_cache.opportunities[0].frontier;
        const auto f2 = d2.context_cache.opportunities[0].frontier;
        check(f1 == f2 && f1 > 0 && f1 < d1.token_ids.size(),
              "stable_frontier fallback did not produce a consistent nonzero frontier");
        const std::string prefix = fx.resources.text.tokenizer->decode(
            std::span<const int>(d1.token_ids).first(f1));
        check(prefix.ends_with("Status: approved") &&
                  fx.resources.text.tokenizer->decode({&d1.token_ids[f1], 1}) == ".\n\n",
              "stable_frontier fallback did not stop cleanly before merged '.\\n\\n' token");
        check(std::equal(d1.token_ids.begin(), d1.token_ids.begin() + f1, d2.token_ids.begin()),
              "Candidate prompts diverged before stable_frontier fallback");
    }

    // 5. Non-merged LeadingInstructionBoundary still resolves to exact_frontier, and merged
    //    MessagePartBoundary across adjacent text parts also falls back to stable_frontier.
    {
        const std::string clean_sys = "Policy: ok";
        PromptInput clean_in;
        clean_in.options.enable_thinking = false;
        clean_in.messages                = {
            {.role = ChatRole::System, .parts = {{.text = clean_sys}}},
            {.role = ChatRole::User, .parts = {{.text = "Query"}}},
        };
        clean_in.context_cache.allow_engine_automatic_shared_prefixes = false;
        clean_in.context_cache.markers.push_back(PromptCacheMarker{
            .kind                      = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence                  = SharedCandidateEvidence::ExplicitBoundary,
            .location                  = PromptCacheMarkerLocation::LeadingInstructionBoundary,
            .leading_instruction_bytes = static_cast<std::uint32_t>(clean_sys.size()),
        });
        const auto clean_p  = frontend.prepare(std::move(clean_in));
        const auto& clean_d = PreparedPromptAccess::view(clean_p);
        check(clean_d.context_cache.opportunities.size() == 1,
              "Exact LeadingInstructionBoundary was lost");
        const std::string clean_prefix = fx.resources.text.tokenizer->decode(
            std::span<const int>(clean_d.token_ids)
                .first(clean_d.context_cache.opportunities[0].frontier));
        check(clean_prefix.ends_with(clean_sys),
              "Exact LeadingInstructionBoundary did not keep exact_frontier");

        PromptInput part_in;
        part_in.options.enable_thinking = false;
        part_in.messages                = {
            {.role = ChatRole::User, .parts = {{.text = "State."}, {.text = "\n\nQuestion"}}},
        };
        part_in.context_cache.allow_engine_automatic_shared_prefixes = false;
        part_in.context_cache.markers.push_back(PromptCacheMarker{
            .after_message_count      = 1,
            .kind                     = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence                 = SharedCandidateEvidence::ExplicitBoundary,
            .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
            .after_message_part_count = 1,
        });
        const auto part_p  = frontend.prepare(std::move(part_in));
        const auto& part_d = PreparedPromptAccess::view(part_p);
        check(part_d.context_cache.opportunities.size() == 1,
              "Merged text MessagePartBoundary was dropped instead of using stable_frontier");
        const auto f_part = part_d.context_cache.opportunities[0].frontier;
        check(fx.resources.text.tokenizer->decode(
                  std::span<const int>(part_d.token_ids).first(f_part))
                      .ends_with("State") &&
                  fx.resources.text.tokenizer->decode({&part_d.token_ids[f_part], 1}) == ".\n\n",
              "Merged text MessagePartBoundary did not fall back to stable_frontier");
    }
}

} // namespace

int main() {
    try {
        recipient_preview();
        check(!valid_tool_name("self", 64) && !valid_tool_name("user", 64) &&
                  !valid_tool_name("commentary", 64) && valid_tool_name("orders.lookup", 64),
              "recipient and tool names collided");
        tool_call(false);
        tool_call(true);
        media_expansion();
        vision_window();
        thinking_disabled_and_boundaries();
        media_and_bpe_merge_cache_boundaries();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

// Model-output parser (common_chat_parse, common/chat.cpp + common/peg-parser): what the server runs
// on every generated response to split content, reasoning blocks and tool calls.
// The PEG parser for each bundled chat template (models/templates/*.jinja) is built once at start-up
// exactly as the server builds it (common_chat_templates_apply with tools + thinking), and kept as
// its serialised form; per input it is re-loaded like the server does per request
// (server-context.cpp: chat_parser_params.parser.load(...)).
// Input: byte 0 picks the template, byte 1 the flags (is_partial, reasoning format, reasoning in
// content, parse tool calls); the rest is the model output text.
#include "chat.h"
#include "fuzz_common.h"
#include <algorithm>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <vector>

struct parse_slot { common_chat_format format; std::string generation_prompt; std::string parser; };
static std::vector<parse_slot> g_slots;   // read-only after LLVMFuzzerInitialize

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    std::string dir = fuzz_models_dir() + "/templates";
    std::vector<std::string> names;
    if (DIR *d = opendir(dir.c_str())) {
        while (dirent *e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 6 && n.compare(n.size() - 6, 6, ".jinja") == 0) names.push_back(n);
        }
        closedir(d);
    }
    std::sort(names.begin(), names.end());
    for (const auto &n : names) {
        parse_slot slot{COMMON_CHAT_FORMAT_CONTENT_ONLY, "", ""};
        try {
            std::ifstream f(dir + "/" + n);
            std::stringstream ss; ss << f.rdbuf();
            auto tmpls = common_chat_templates_init(nullptr, ss.str(), "<s>", "</s>");
            common_chat_templates_inputs in;
            in.now = std::chrono::system_clock::time_point(std::chrono::seconds(1700000000));
            in.add_generation_prompt = true;
            in.use_jinja = true;
            in.enable_thinking = true;
            in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            common_chat_msg usr; usr.role = "user"; usr.content = "What time is it in Paris?";
            in.messages = {usr};
            common_chat_tool t1; t1.name = "get_time"; t1.description = "Get the time";
            t1.parameters = R"({"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]})";
            common_chat_tool t2; t2.name = "add"; t2.description = "Add numbers";
            t2.parameters = R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"number"},"opt":{"type":"array","items":{"type":"boolean"}}},"required":["a","b"]})";
            in.tools = {t1, t2};
            in.parallel_tool_calls = true;
            auto p = common_chat_templates_apply(tmpls.get(), in);
            slot = {p.format, p.generation_prompt, p.parser};
        } catch (const std::exception &) {
            // template unusable here: its slot stays a content-only parser
        }
        g_slots.push_back(slot);
    }
    if (g_slots.empty()) g_slots.push_back({COMMON_CHAT_FORMAT_CONTENT_ONLY, "", ""});
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2) return -1;
    const parse_slot &slot = g_slots[data[0] % g_slots.size()];
    const uint8_t flags = data[1];
    std::string text((const char *)data + 2, size - 2);
    try {
        common_chat_parser_params pp;
        pp.format = slot.format;
        pp.generation_prompt = slot.generation_prompt;
        pp.reasoning_format = (flags & 2) ? COMMON_REASONING_FORMAT_DEEPSEEK : COMMON_REASONING_FORMAT_NONE;
        pp.reasoning_in_content = flags & 4;
        pp.parse_tool_calls = !(flags & 8);
        if (!slot.parser.empty()) pp.parser.load(slot.parser);
        common_chat_msg msg = common_chat_parse(text, flags & 1, pp);
        volatile size_t sink = msg.content.size() + msg.reasoning_content.size();
        for (const auto &tc : msg.tool_calls) sink += tc.name.size() + tc.arguments.size() + tc.id.size();
        (void)sink;
    } catch (const std::exception &) {
        // documented failure mode: common_chat_peg_parse throws std::runtime_error on unparsable output
    }
    return 0;
}

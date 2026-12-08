// Jinja chat templates (common/jinja lexer/parser/runtime + common/chat.cpp format detection),
// the template a GGUF model ships in tokenizer.chat_template or a server --chat-template-file.
// The input is the template source; it is rendered with a fixed conversation (with and without
// tools / generation prompt). The clock is pinned so the result depends only on the input.
#include "chat.h"
#include <cstdint>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return -1;
    const uint8_t flags = data[0];
    std::string tmpl((const char *)data + 1, size - 1);
    // Contract: with model == nullptr the override must be non-empty (common/chat.cpp:603
    // GGML_ASSERT(model != nullptr) when chat_template_override is empty).
    if (tmpl.empty()) return -1;
    try {
        auto tmpls = common_chat_templates_init(nullptr, tmpl, "<s>", "</s>");
        if (!tmpls) return 0;
        common_chat_templates_inputs in;
        in.now = std::chrono::system_clock::time_point(std::chrono::seconds(1700000000));
        in.add_generation_prompt = flags & 1;
        in.use_jinja = true;
        common_chat_msg sys; sys.role = "system"; sys.content = "You are helpful.";
        common_chat_msg usr; usr.role = "user"; usr.content = "What is 2+2? <b>&amp;</b>";
        common_chat_msg ast; ast.role = "assistant"; ast.content = "4"; ast.reasoning_content = "add";
        in.messages = {sys, usr, ast, usr};
        if (flags & 2) {
            common_chat_tool tool;
            tool.name = "get_time";
            tool.description = "Get the time";
            tool.parameters = R"({"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]})";
            in.tools = {tool};
            in.parallel_tool_calls = flags & 4;
        }
        in.enable_thinking = flags & 8;
        auto params = common_chat_templates_apply(tmpls.get(), in);
        (void)params;
    } catch (const std::exception &) {
    }
    return 0;
}

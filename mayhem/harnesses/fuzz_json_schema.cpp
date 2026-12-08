// JSON-schema -> GBNF converter (refs, patterns/regex, ranges, anyOf/allOf), as used for the
// server's "json_schema"/response_format and tool definitions.
#include "json-schema-to-grammar.h"
#include <nlohmann/json.hpp>
#include <cstdint>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    auto schema = nlohmann::ordered_json::parse(data, data + size, nullptr, false);
    if (schema.is_discarded()) return -1;
    try {
        std::string g = json_schema_to_grammar(schema);
        (void)g;
    } catch (const std::exception &) {
    }
    return 0;
}

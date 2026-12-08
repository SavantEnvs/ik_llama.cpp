// Partial-JSON healing (common/json-partial.cpp), applied to streamed model output / tool-call args.
#include "json-partial.h"
#include <cstdint>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    std::string in((const char *)data, size);
    common_json out;
    try {
        if (common_json_parse(in, "$llama.cpp.json$", out)) {
            std::string s = out.json.dump();
            (void)s;
        }
    } catch (const std::exception &) {
    }
    return 0;
}

// GBNF grammar parser + grammar construction (left-recursion check, stacks) through the public
// llama_sampler_init_grammar, with a bundled vocab (llama-spm), as the server/CLI do for a
// user-supplied --grammar / "grammar" request field.
#include "llama.h"
#include "fuzz_common.h"

static void quiet_log(enum ggml_log_level, const char *, void *) {}
static llama_model *g_model;

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.use_mmap = false;
    std::string p = fuzz_models_dir() + "/ggml-vocab-llama-spm.gguf";
    g_model = llama_model_load_from_file(p.c_str(), mp);
    if (!g_model) { fprintf(stderr, "fuzz_grammar: cannot load %s\n", p.c_str()); abort(); }
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    std::string text((const char *)data, size);
    struct llama_grammar *g = llama_sampler_init_grammar(llama_model_get_vocab(g_model), text.c_str(), "root");
    if (g) llama_grammar_free(g);
    return 0;
}

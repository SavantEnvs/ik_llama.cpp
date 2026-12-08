// Session / KV-cache state restore on an untrusted blob, against a tiny generated llama model
// (fuzz_tiny_model.h). The first byte picks the entry point, the rest is the state:
//   0: llama_state_set_data            (full context state: rng, logits, embeddings, KV cache)
//   1: llama_state_seq_set_data        (one sequence's KV cache, into seq 1)
//   2: llama_state_load_file           (session file: magic, version, tokens, then the state)
//   3: llama_state_seq_load_file       (sequence session file)
// These run llama_data_read / state_read_meta / state_read_data in src/llama.cpp. A fresh context is
// created per input and freed after it, so no restored state reaches the next input; the model is
// read-only.
#include "fuzz_tiny_model.h"

static llama_model *g_model;

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    llama_log_set(tiny_quiet_log, nullptr);
    llama_backend_init();
    g_model = tiny_model_load();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return -1;
    const uint8_t mode = data[0] & 3;
    data++; size--;
    llama_context *ctx = llama_init_from_model(g_model, tiny_ctx_params());
    if (!ctx) abort();
    std::vector<llama_token> toks(64);
    size_t n_tok = 0;
    switch (mode) {
    case 0: llama_state_set_data(ctx, data, size); break;
    case 1: llama_state_seq_set_data(ctx, data, size, 1, 0); break;
    case 2:
    case 3: {
        std::string path = fuzz_write_tmp(data, size);
        if (path.empty()) break;
        if (mode == 2) llama_state_load_file(ctx, path.c_str(), toks.data(), toks.size(), &n_tok);
        else llama_state_seq_load_file(ctx, path.c_str(), 1, toks.data(), toks.size(), &n_tok);
        unlink(path.c_str());
        break;
    }
    }
    llama_free(ctx);
    return 0;
}

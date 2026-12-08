// Tokenizers on untrusted text: the bundled upstream vocab GGUFs (SPM, BPE with several regex
// pre-tokenizers, WPM) are loaded once (read-only afterwards); byte 0 picks the vocab and the
// add_special/parse_special flags, the rest is tokenized, every token rendered and detokenized.
#include "llama.h"
#include "fuzz_common.h"
#include <vector>

static void quiet_log(enum ggml_log_level, const char *, void *) {}
static std::vector<llama_model *> g_models;

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    static const char *names[] = {"llama-spm", "bert-bge", "phi-3", "deepseek-coder", "gpt-2", "falcon",
                                  "starcoder", "baichuan"};
    std::string dir = fuzz_models_dir();
    for (const char *n : names) {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.use_mmap = false;
        std::string p = dir + "/ggml-vocab-" + n + ".gguf";
        llama_model *m = llama_model_load_from_file(p.c_str(), mp);
        if (!m) { fprintf(stderr, "fuzz_tokenize: cannot load %s\n", p.c_str()); abort(); }
        g_models.push_back(m);
    }
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return -1;
    const uint8_t sel = data[0];
    const llama_vocab *vocab = llama_model_get_vocab(g_models[sel % g_models.size()]);
    const bool add_special = sel & 0x10, parse_special = sel & 0x20;
    const char *text = (const char *)data + 1;
    const int len = (int)(size - 1);
    std::vector<llama_token> toks(len + 16);
    int n = llama_vocab_tokenize(vocab, text, len, toks.data(), (int)toks.size(), add_special, parse_special);
    if (n < 0) {
        toks.resize(-n);
        n = llama_vocab_tokenize(vocab, text, len, toks.data(), (int)toks.size(), add_special, parse_special);
    }
    if (n <= 0) return 0;
    toks.resize(n);
    char piece[512];
    for (llama_token t : toks) llama_token_to_piece_vocab(vocab, t, piece, sizeof(piece), sel & 0x40 ? 1 : 0, sel & 0x80);
    std::vector<char> out(size * 4 + 64);
    int m = llama_detokenize(vocab, toks.data(), n, out.data(), (int)out.size(), sel & 0x40, sel & 0x80);
    if (m < 0) {
        out.resize(-m);
        llama_detokenize(vocab, toks.data(), n, out.data(), (int)out.size(), sel & 0x40, sel & 0x80);
    }
    return 0;
}

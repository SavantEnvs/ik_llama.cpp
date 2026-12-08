// Model loader on an untrusted GGUF: llama_model_load_from_file(vocab_only) runs the GGUF parser,
// llama-model-loader, hparams/arch and the SPM/BPE/WPM/UGM vocab initialisation; on success the
// loaded vocab tokenizes and detokenizes a fixed string.
#include "llama.h"
#include "fuzz_common.h"
#include <vector>

static void quiet_log(enum ggml_log_level, const char *, void *) {}

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    std::string path = fuzz_write_tmp(data, size);
    if (path.empty()) return 0;
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.use_mmap = false;
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(path.c_str(), mp);
    unlink(path.c_str());
    if (!model) return 0;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    static const char text[] = "Hello world! <|im_start|>user\n\t 123 \xc3\xa9\xe4\xb8\xad <s></s>";
    std::vector<llama_token> toks(256);
    int n = llama_vocab_tokenize(vocab, text, (int)strlen(text), toks.data(), (int)toks.size(), true, true);
    if (n > 0) {
        toks.resize(n);
        char piece[256];
        for (llama_token t : toks) llama_token_to_piece_vocab(vocab, t, piece, sizeof(piece), 0, true);
        std::vector<char> out(4096);
        llama_detokenize(vocab, toks.data(), n, out.data(), (int)out.size(), false, true);
    }
    char desc[256];
    llama_model_desc(model, desc, sizeof(desc));
    llama_free_model(model);
    return 0;
}

// User-supplied adapter GGUFs against a tiny generated llama model (fuzz_tiny_model.h): the input
// file goes to llama_lora_adapter_init (metadata checks, lora_a/lora_b pairing, shape checks against
// the base model, tensor reads) and to common's llama_control_vector_load (direction.<layer>
// tensors). The model starts with no adapters; llama_lora_adapter_init registers the adapter in the
// model's set in its constructor and, when loading then fails, leaks it there. So after each input
// every adapter in the set is freed (as ~llama_model does; ~llama_lora_adapter erases itself), which
// puts the model back to its read-only initial state for the next input.
#include "fuzz_tiny_model.h"
#include "llama-model.h"
#include <string>

// common.h can't be included next to the internal llama-model.h (both define LLM_KV_SPLIT_*), so
// these are common.h's own declarations of the control-vector loader, verbatim.
struct llama_control_vector_data {
    int n_embd;
    std::vector<float> data;
};
struct llama_control_vector_load_info {
    float strength;
    std::string fname;
};
llama_control_vector_data llama_control_vector_load(const std::vector<llama_control_vector_load_info> & load_infos);

static llama_model *g_model;

extern "C" int LLVMFuzzerInitialize(int *, char ***) {
    llama_log_set(tiny_quiet_log, nullptr);
    llama_backend_init();
    g_model = tiny_model_load();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    std::string path = fuzz_write_tmp(data, size);
    if (path.empty()) return 0;
    llama_lora_adapter_init(g_model, path.c_str());
    while (!g_model->lora_adapters.empty()) llama_lora_adapter_free(*g_model->lora_adapters.begin());
    llama_control_vector_data cv = llama_control_vector_load({{1.0f, path}});
    (void)cv;
    unlink(path.c_str());
    return 0;
}

// GGUF container parser: gguf_init_from_file with tensor data allocation, then every accessor and a
// metadata re-serialisation (what examples/gguf, gguf-split and the model loader do with a file).
#include "ggml.h"
#include "fuzz_common.h"
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    std::string path = fuzz_write_tmp(data, size);
    if (path.empty()) return 0;
    struct ggml_context *ctx_data = nullptr;
    struct gguf_init_params params = { /*no_alloc=*/false, /*ctx=*/&ctx_data };
    struct gguf_context *ctx = gguf_init_from_file(path.c_str(), params);
    unlink(path.c_str());
    if (!ctx) return 0;
    volatile size_t sink = gguf_get_version(ctx) + gguf_get_alignment(ctx) + gguf_get_data_offset(ctx);
    const int n_kv = gguf_get_n_kv(ctx);
    for (int i = 0; i < n_kv; ++i) {
        const char *key = gguf_get_key(ctx, i);
        sink += strlen(key) + gguf_find_key(ctx, key);
        switch (gguf_get_kv_type(ctx, i)) {
            case GGUF_TYPE_UINT8:   sink += gguf_get_val_u8(ctx, i); break;
            case GGUF_TYPE_INT8:    sink += gguf_get_val_i8(ctx, i); break;
            case GGUF_TYPE_UINT16:  sink += gguf_get_val_u16(ctx, i); break;
            case GGUF_TYPE_INT16:   sink += gguf_get_val_i16(ctx, i); break;
            case GGUF_TYPE_UINT32:  sink += gguf_get_val_u32(ctx, i); break;
            case GGUF_TYPE_INT32:   sink += gguf_get_val_i32(ctx, i); break;
            case GGUF_TYPE_UINT64:  sink += gguf_get_val_u64(ctx, i); break;
            case GGUF_TYPE_INT64:   sink += gguf_get_val_i64(ctx, i); break;
            case GGUF_TYPE_BOOL:    sink += gguf_get_val_bool(ctx, i); break;
            case GGUF_TYPE_FLOAT32: sink += (size_t)(gguf_get_val_f32(ctx, i) != 0); break;
            case GGUF_TYPE_FLOAT64: sink += (size_t)(gguf_get_val_f64(ctx, i) != 0); break;
            case GGUF_TYPE_STRING:  sink += strlen(gguf_get_val_str(ctx, i)); break;
            case GGUF_TYPE_ARRAY: {
                const int n = gguf_get_arr_n(ctx, i);
                if (gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
                    for (int j = 0; j < n; ++j) sink += strlen(gguf_get_arr_str(ctx, i, j));
                } else {
                    sink += (size_t)gguf_get_arr_data(ctx, i);
                }
                break;
            }
            default: break;
        }
    }
    const int n_t = gguf_get_n_tensors(ctx);
    for (int i = 0; i < n_t; ++i) {
        const char *name = gguf_get_tensor_name(ctx, i);
        sink += gguf_get_tensor_offset(ctx, i) + (size_t)gguf_get_tensor_type(ctx, i) + gguf_find_tensor(ctx, name);
    }
    const size_t meta = gguf_get_meta_size(ctx);
    if (meta < (64u << 20)) {
        std::vector<uint8_t> buf(meta);
        gguf_get_meta_data(ctx, buf.data());
        sink += buf.size();
    }
    (void)sink;
    gguf_free(ctx);
    if (ctx_data) ggml_free(ctx_data);
    return 0;
}

// Quantization kernels (ggml-quants.c + iqk_quantize.cpp), incl. Q2_0 and the IQ2/IQ1 families.
// byte0: type index into an allow-list of row-wise (non-repacked) types; byte1 bit0: mode.
//  mode 0: the rest becomes float rows (int16 -> float, finite by construction, as model weights
//          are) -> ggml_quantize_chunk (imatrix from the input where the type needs one) -> to_float.
//  mode 1: the rest is raw quantized blocks, as read from a model file -> to_float.
#include "ggml.h"
#include <cstdint>
#include <cstring>
#include <vector>

static const ggml_type kTypes[] = {
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q6_0, GGML_TYPE_Q8_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q2_0,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_KS,
    GGML_TYPE_IQ4_KSS, GGML_TYPE_IQ5_KS, GGML_TYPE_IQ2_K, GGML_TYPE_IQ2_KS, GGML_TYPE_IQ3_K,
    GGML_TYPE_IQ3_KS, GGML_TYPE_IQ2_KL, GGML_TYPE_IQ4_K, GGML_TYPE_IQ5_K, GGML_TYPE_IQ6_K,
    GGML_TYPE_MXFP4, GGML_TYPE_F16, GGML_TYPE_BF16,
};
static const int64_t kRow = 256;  // a multiple of every allow-listed block size (QK_K = 256)

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2) return -1;
    const ggml_type type = kTypes[data[0] % (sizeof(kTypes) / sizeof(kTypes[0]))];
    const bool raw = data[1] & 1;
    data += 2; size -= 2;
    ggml_type_traits_t tt = ggml_internal_get_type_traits(type);
    if (!tt.to_float) return -1;
    const size_t row_size = ggml_row_size(type, kRow);
    std::vector<float> out;
    if (raw) {
        int64_t nrows = (int64_t)(size / row_size);
        if (nrows == 0 || nrows > 16) return -1;
        out.resize(nrows * kRow);
        std::vector<uint8_t> q(data, data + nrows * row_size);
        for (int64_t r = 0; r < nrows; ++r) tt.to_float(q.data() + r * row_size, out.data() + r * kRow, kRow);
        return 0;
    }
    int64_t nrows = (int64_t)(size / (2 * kRow));
    if (nrows == 0) return -1;
    if (nrows > 4) nrows = 4;
    std::vector<float> src(nrows * kRow);
    for (size_t i = 0; i < src.size(); ++i) {
        int16_t v; memcpy(&v, data + 2 * i, 2);
        src[i] = v / 1024.0f;
    }
    std::vector<float> imatrix(kRow, 1.0f);
    const size_t used = nrows * kRow * 2;
    for (int64_t i = 0; i < kRow && used + i < size; ++i) imatrix[i] = 0.01f + data[used + i] / 16.0f;
    std::vector<uint8_t> q(nrows * row_size + 64);
    ggml_quantize_chunk(type, src.data(), q.data(), 0, nrows, kRow, imatrix.data(), nullptr);
    out.resize(nrows * kRow);
    for (int64_t r = 0; r < nrows; ++r) tt.to_float(q.data() + r * row_size, out.data() + r * kRow, kRow);
    return 0;
}

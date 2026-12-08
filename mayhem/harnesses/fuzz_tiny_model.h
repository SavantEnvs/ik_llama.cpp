// A tiny full llama model for the harnesses that need real weights (state restore, LoRA): the repo
// only ships vocab-only GGUFs, so LLVMFuzzerInitialize writes one with the gguf_* writer. It takes
// the llama SPM vocab from models/ggml-vocab-llama-spm.gguf and adds a 1-layer llama with
// n_embd 32, 4 heads (2 KV heads), n_ff 64 and deterministic F32 weights, then loads it from a temp
// file with use_mmap=false. The model is read-only afterwards.
#pragma once
#include "llama.h"
#include "ggml.h"
#include "fuzz_common.h"
#include <vector>

static const int TINY_N_EMBD = 32, TINY_N_HEAD = 4, TINY_N_HEAD_KV = 2, TINY_N_FF = 64;

static void tiny_quiet_log(enum ggml_log_level, const char *, void *) {}

static llama_model *tiny_model_load() {
    std::string vocab_path = fuzz_models_dir() + "/ggml-vocab-llama-spm.gguf";
    gguf_init_params vp = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context *vocab = gguf_init_from_file(vocab_path.c_str(), vp);
    if (!vocab) { fprintf(stderr, "tiny model: cannot read %s\n", vocab_path.c_str()); abort(); }
    int tok_key = gguf_find_key(vocab, "tokenizer.ggml.tokens");
    if (tok_key < 0) abort();
    const int n_vocab = gguf_get_arr_n(vocab, tok_key);

    gguf_context *g = gguf_init_empty();
    gguf_set_kv(g, vocab);
    gguf_free(vocab);
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "general.name", "fuzz-tiny-llama");
    gguf_set_val_u32(g, "llama.context_length", 256);
    gguf_set_val_u32(g, "llama.embedding_length", TINY_N_EMBD);
    gguf_set_val_u32(g, "llama.block_count", 1);
    gguf_set_val_u32(g, "llama.feed_forward_length", TINY_N_FF);
    gguf_set_val_u32(g, "llama.attention.head_count", TINY_N_HEAD);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", TINY_N_HEAD_KV);
    gguf_set_val_u32(g, "llama.rope.dimension_count", TINY_N_EMBD / TINY_N_HEAD);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    const int64_t kv = (int64_t)TINY_N_EMBD / TINY_N_HEAD * TINY_N_HEAD_KV;
    struct { const char *name; int64_t ne0, ne1; } specs[] = {
        {"token_embd.weight", TINY_N_EMBD, n_vocab},
        {"output_norm.weight", TINY_N_EMBD, 1},
        {"blk.0.attn_norm.weight", TINY_N_EMBD, 1},
        {"blk.0.attn_q.weight", TINY_N_EMBD, TINY_N_EMBD},
        {"blk.0.attn_k.weight", TINY_N_EMBD, kv},
        {"blk.0.attn_v.weight", TINY_N_EMBD, kv},
        {"blk.0.attn_output.weight", TINY_N_EMBD, TINY_N_EMBD},
        {"blk.0.ffn_norm.weight", TINY_N_EMBD, 1},
        {"blk.0.ffn_gate.weight", TINY_N_EMBD, TINY_N_FF},
        {"blk.0.ffn_down.weight", TINY_N_FF, TINY_N_EMBD},
        {"blk.0.ffn_up.weight", TINY_N_EMBD, TINY_N_FF},
    };
    size_t bytes = 0;
    for (auto &s : specs) bytes += (size_t)s.ne0 * s.ne1 * sizeof(float) + 256;
    ggml_init_params ip = { bytes + 64 * ggml_tensor_overhead(), nullptr, false };
    ggml_context *tctx = ggml_init(ip);
    uint32_t seed = 12345;
    for (auto &s : specs) {
        ggml_tensor *t = s.ne1 == 1 ? ggml_new_tensor_1d(tctx, GGML_TYPE_F32, s.ne0)
                                    : ggml_new_tensor_2d(tctx, GGML_TYPE_F32, s.ne0, s.ne1);
        ggml_set_name(t, s.name);
        float *d = (float *)t->data;
        const bool norm = strstr(s.name, "norm") != nullptr;
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            seed = seed * 1103515245u + 12345u;
            d[i] = norm ? 1.0f : ((int)((seed >> 16) & 0xff) - 128) / 1024.0f;
        }
        gguf_add_tensor(g, t);
    }
    std::string path = fuzz_write_tmp(nullptr, 0);
    if (path.empty()) abort();
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(tctx);

    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = false;
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(path.c_str(), mp);
    unlink(path.c_str());
    if (!model) { fprintf(stderr, "tiny model: load failed\n"); abort(); }
    return model;
}

static llama_context_params tiny_ctx_params() {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_seq_max = 2;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    return cp;
}

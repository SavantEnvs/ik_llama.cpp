// Shared helpers for the ik_llama.cpp fuzz harnesses.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <limits.h>

// Write the fuzz input to a private temp file (the GGUF/ngram readers only take a path; this fork
// has no gguf_init_from_buffer). Returns the path ("" on failure). Caller unlinks it.
static inline std::string fuzz_write_tmp(const uint8_t *data, size_t size) {
    const char *dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = "/tmp";
    std::string path = std::string(dir) + "/ikllama-fuzz-XXXXXX";
    int fd = mkstemp(&path[0]);
    if (fd < 0) return "";
    size_t off = 0;
    while (off < size) {
        ssize_t n = write(fd, data + off, size - off);
        if (n <= 0) { close(fd); unlink(path.c_str()); return ""; }
        off += (size_t)n;
    }
    close(fd);
    return path;
}

// Directory of the bundled upstream models/ (vocab-only GGUFs), found relative to this binary
// (<repo>/out/<fuzzer>) so no absolute path is baked in.
static inline std::string fuzz_models_dir() {
    char buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return "models";
    buf[n] = 0;
    std::string p(buf);
    p = p.substr(0, p.rfind('/'));       // .../out
    p = p.substr(0, p.rfind('/'));       // repo root
    return p + "/models";
}

#!/usr/bin/env bash
# mayhem/build.sh — build the ik_llama.cpp fuzz harnesses (ASan+UBSan+SanCov over ggml, llama and
# common) and, separately with normal flags, upstream's test-tokenizer-0 for mayhem/test.sh.
# Re-runnable (CMake build dirs are reused) and offline (no FetchContent; curl is off).
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
# UBSan's -fsanitize=function is relaxed (only when sanitizers are on): ggml dispatches every
# (de)quantizer through its type-traits table, which stores dequantize_row_<t>(const block_<t>*, ...)
# as the generic ggml_to_float_t(const void*, ...); each call through the table would trip it.
# ASan and the rest of UBSan stay on and halting.
[ -z "$SANITIZER_FLAGS" ] || SANITIZER_FLAGS="$SANITIZER_FLAGS -fno-sanitize=function"
export SANITIZER_FLAGS DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS COVERAGE_FLAGS
cd "$SRC"

# Options shared by both builds: static libs, portable ISA (no -march=native), no OpenMP/curl/GPU,
# and the all-quant IQK flash-attention instantiations off (not reached by any harness; turning
# GGML_IQK_FLASH_ATTENTION fully off leaves ggml.c with unresolved iqk_flash_attn_* references).
COMMON_OPTS=(-DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF
             -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
             -DGGML_IQK_FA_ALL_QUANTS=OFF)

# 1) Sanitized + coverage-instrumented project libraries.
FUZZ_FLAGS="$SANITIZER_FLAGS -fsanitize=fuzzer-no-link $DEBUG_FLAGS"
# UBSan's pointer-overflow is relaxed for the C sources only (ggml.c, ggml-quants.c, ...):
# ggml_graph_nbytes() sizes every graph by bumping a NULL pointer (incr_ptr_aligned(&p=0, ...)),
# so each ggml_graph_overhead_custom() call, i.e. every RPC GRAPH_COMPUTE, would trip it before
# reaching the graph code. The C++ sources (llama, common, ggml-rpc, iqk) keep it.
# UBSan's alignment check is relaxed for the C++ sources only: the RPC GRAPH_COMPUTE/RECOMPUTE wire
# format puts the rpc_tensor array at offset 12+8*n_nodes of the message buffer (always 4 mod 8),
# so rpc_server::graph_compute reads tensors[i].id misaligned (ggml-rpc.cpp:1899) on every graph,
# including the ones upstream's own client sends. The C sources (ggml.c's GGUF reader) keep it.
FUZZ_CFLAGS="$FUZZ_FLAGS" FUZZ_CXXFLAGS="$FUZZ_FLAGS"
if [ -n "$SANITIZER_FLAGS" ]; then
  FUZZ_CFLAGS="$FUZZ_CFLAGS -fno-sanitize=pointer-overflow"
  FUZZ_CXXFLAGS="$FUZZ_CXXFLAGS -fno-sanitize=alignment"
fi
# GGML_RPC=ON adds the RPC backend/server (ggml-rpc.cpp) to libggml for fuzz_rpc_server.
cmake -S . -B build-fuzz -DCMAKE_BUILD_TYPE=RelWithDebInfo "${COMMON_OPTS[@]}" -DLLAMA_BUILD_TESTS=OFF -DGGML_RPC=ON \
      -DCMAKE_C_FLAGS="$FUZZ_CFLAGS" -DCMAKE_CXX_FLAGS="$FUZZ_CXXFLAGS" \
      -DCMAKE_C_FLAGS_RELWITHDEBINFO="-O1" -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O1"
cmake --build build-fuzz -j"$MAYHEM_JOBS" --target llama common

LIBS=(build-fuzz/common/libcommon.a build-fuzz/src/libllama.a build-fuzz/ggml/src/libggml.a)
BUILD_INFO=$(find build-fuzz/common -name 'build-info.cpp.o' | head -n1)
INC=(-Iinclude -Iggml/include -Isrc -Icommon -Ivendor -Ivendor/nlohmann -Imayhem/harnesses)

# 2) Each harness twice: libFuzzer binary + run-once standalone reproducer, both into out/.
mkdir -p out
$CXX $SANITIZER_FLAGS $DEBUG_FLAGS -c mayhem/lsan_off.cc -o out/lsan_off.o
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o out/standalone_main.o
for h in fuzz_gguf fuzz_model_vocab fuzz_tokenize fuzz_grammar fuzz_quant fuzz_json_schema \
         fuzz_json_partial fuzz_chat_template fuzz_chat_parse fuzz_rpc_server fuzz_state fuzz_lora; do
  $CXX -std=c++17 $SANITIZER_FLAGS $DEBUG_FLAGS -O1 "${INC[@]}" -c "mayhem/harnesses/$h.cpp" -o "out/$h.o"
  $CXX $SANITIZER_FLAGS $DEBUG_FLAGS $LIB_FUZZING_ENGINE "out/$h.o" out/lsan_off.o $BUILD_INFO "${LIBS[@]}" \
       -lpthread -ldl -lm -o "out/$h"
  $CXX $SANITIZER_FLAGS $DEBUG_FLAGS "out/$h.o" out/standalone_main.o out/lsan_off.o $BUILD_INFO "${LIBS[@]}" \
       -lpthread -ldl -lm -o "out/$h-standalone"
done

# 3) Upstream's tokenizer known-answer test, normal flags, its own build tree.
cmake -S . -B build-test -DCMAKE_BUILD_TYPE=Release "${COMMON_OPTS[@]}" -DLLAMA_BUILD_TESTS=ON \
      -DCMAKE_C_FLAGS="$COVERAGE_FLAGS" -DCMAKE_CXX_FLAGS="$COVERAGE_FLAGS"
cmake --build build-test -j"$MAYHEM_JOBS" --target test-tokenizer-0

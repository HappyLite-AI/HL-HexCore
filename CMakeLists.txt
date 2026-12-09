cmake_minimum_required(VERSION 3.24)

# ---------------------------------------------------------------------
# HexCore -- build + test.
#
#   Host-only (no CUDA needed; the host library is header-only C++20 + POSIX):
#     cmake -S . -B build -DHEXCORE_BUILD_CUDA=OFF && cmake --build build -j
#     ctest --test-dir build --output-on-failure
#
#   With CUDA (kernels, GPU tests, GPU benchmark). Pick your GPU's
#   architecture, e.g. T4 = 75, A100 = 80, L4/4090 = 89, H100 = 90:
#     cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75
#     cmake --build build -j && ctest --test-dir build --output-on-failure
# ---------------------------------------------------------------------
option(HEXCORE_BUILD_CUDA "Build the CUDA kernels, GPU tests and GPU benchmark (needs the CUDA toolkit)" ON)

if(HEXCORE_BUILD_CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        # 75 = Turing (T4), 80 = A100, 89 = Ada, 90 = Hopper
        set(CMAKE_CUDA_ARCHITECTURES 75 80 89 90)
    endif()
    project(hexcore_phase22 LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    # Container images often ship the NVIDIA driver as libcuda.so.1 only (no
    # unversioned name, no toolkit stubs), in which case FindCUDAToolkit does not
    # create the CUDA::cuda_driver imported target and every target_link_libraries
    # below degrades into a literal `-lCUDA::cuda_driver` link error. Reconstruct
    # the target from whatever driver library we can find.
    if(NOT TARGET CUDA::cuda_driver)
        set(_hexcore_cuda_driver "")
        set(_hexcore_cuda_driver_candidates
            "${CUDAToolkit_LIBRARY_ROOT}/lib64/stubs/libcuda.so"
            "${CUDAToolkit_LIBRARY_ROOT}/lib64/libcuda.so"
            "${CUDAToolkit_LIBRARY_ROOT}/targets/x86_64-linux/lib/stubs/libcuda.so"
            "${CUDAToolkit_LIBRARY_ROOT}/targets/x86_64-linux/lib/libcuda.so"
            /usr/local/cuda/lib64/stubs/libcuda.so
            /usr/lib/x86_64-linux-gnu/libcuda.so
            /usr/lib/x86_64-linux-gnu/libcuda.so.1
            /usr/lib/wsl/lib/libcuda.so.1
            /usr/lib64/libcuda.so.1)
        foreach(_c IN LISTS _hexcore_cuda_driver_candidates)
            if(EXISTS "${_c}")
                set(_hexcore_cuda_driver "${_c}")
                break()
            endif()
        endforeach()
        if(NOT _hexcore_cuda_driver)
            file(GLOB_RECURSE _hexcore_cuda_found "/usr/lib/*/libcuda.so*" "/usr/local/*/libcuda.so*")
            if(_hexcore_cuda_found)
                list(GET _hexcore_cuda_found 0 _hexcore_cuda_driver)
            endif()
        endif()
        if(_hexcore_cuda_driver)
            add_library(CUDA::cuda_driver UNKNOWN IMPORTED)
            set_target_properties(CUDA::cuda_driver PROPERTIES
                IMPORTED_LOCATION "${_hexcore_cuda_driver}")
            message(STATUS "hexcore: reconstructed CUDA::cuda_driver -> ${_hexcore_cuda_driver}")
        else()
            message(FATAL_ERROR
                "hexcore: libcuda (NVIDIA driver library) not found. "
                "Install the driver, or the CUDA toolkit stubs (lib64/stubs/libcuda.so).")
        endif()
    endif()
else()
    project(hexcore_phase22 LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# All executables land in build/bin (matches run_hexcore.sh and the docs).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

enable_testing()

# ---------------------------------------------------------------------
# Host-only tests (hexcore/host/*.hpp): no CUDA dependency, compiled as
# plain C++20 with -Wall -Wextra -Werror (same strictness as CI). They run
# on any machine and give the layout math a from-scratch re-derivation to
# be checked against (see kv_cache_config.hpp's top-of-file comment).
#
#   hexcore_host_test(<target> [O2] [ARGS <args...>] [TIMEOUT <s>])
#     builds tests/host/<target>.cpp and registers ctest "host_<target minus test_>".
# ---------------------------------------------------------------------
function(hexcore_host_test target)
    cmake_parse_arguments(T "O2" "TIMEOUT" "ARGS" ${ARGN})
    string(REGEX REPLACE "^test_" "" short_name "${target}")
    add_executable(${target} tests/host/${target}.cpp)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
    if(T_O2)
        target_compile_options(${target} PRIVATE -O2)
    endif()
    target_link_libraries(${target} PRIVATE pthread)
    add_test(NAME host_${short_name} COMMAND ${target} ${T_ARGS})
    if(T_TIMEOUT)
        set_tests_properties(host_${short_name} PROPERTIES TIMEOUT ${T_TIMEOUT})
    endif()
endfunction()

hexcore_host_test(test_layout_consistency)
hexcore_host_test(test_paged_kv_cache)
hexcore_host_test(test_metrics)
hexcore_host_test(test_exceptions_and_metrics)
hexcore_host_test(test_speculative_prefetch)
hexcore_host_test(test_fault_tolerance O2)
hexcore_host_test(test_abi_stability)
hexcore_host_test(test_admission_watermark)
hexcore_host_test(test_copy_on_write)
hexcore_host_test(test_lru_eviction)
hexcore_host_test(test_memory_safety_preflight)
hexcore_host_test(test_combinatorial_stress)
hexcore_host_test(test_extreme_boundary_attacks)
hexcore_host_test(test_extreme_concurrency_stress TIMEOUT 300)
hexcore_host_test(test_prometheus_exporter)
hexcore_host_test(test_prometheus_hardening TIMEOUT 120)

# Regression tests from deliberate bug-hunting passes:
# test_overflow_regression pins a REAL signed-integer-overflow bug that was
# fixed (see safe_blocks_needed() in kv_cache_config.hpp);
# test_adversarial_boundaries covers further boundary/edge-case findings.
hexcore_host_test(test_overflow_regression)
hexcore_host_test(test_adversarial_boundaries)

# Property-based fuzz test: invariants checked after every single random
# operation. argv[1] = seed, argv[2] = operation count (default 200,000,
# which is slow under sanitizers; 50,000 here keeps ctest quick).
hexcore_host_test(test_fuzz_paged_kv_cache O2 ARGS 42 50000 TIMEOUT 300)

# DELIBERATE misuse: demonstrates the data race that happens when the
# documented thread-safety contract is violated. The two threads take strict
# turns (relaxed atomics: no happens-before), so nothing overlaps in real time:
# it exits 0 in any build, and ThreadSanitizer reports the race every run.
hexcore_host_test(test_concurrent_misuse)

# Same test as above, built with ThreadSanitizer, as separate opt-in
# targets -- this is what actually backs the "lock-free, race-free" claim
# for LockFreeRingBuffer. Not part of `all` (TSan roughly halves speed);
# build explicitly:  cmake --build build --target test_speculative_prefetch_tsan
add_executable(test_speculative_prefetch_tsan EXCLUDE_FROM_ALL tests/host/test_speculative_prefetch.cpp)
target_include_directories(test_speculative_prefetch_tsan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_speculative_prefetch_tsan PRIVATE cxx_std_20)
target_compile_options(test_speculative_prefetch_tsan PRIVATE -fsanitize=thread)
target_link_options(test_speculative_prefetch_tsan PRIVATE -fsanitize=thread)
target_link_libraries(test_speculative_prefetch_tsan PRIVATE pthread)
# cmake/run_tsan.sh retries when TSan itself cannot start (environment ASLR problem) and exits 77,
# which ctest reports as SKIPPED, instead of failing the test for a reason unrelated to the code.
add_test(NAME host_speculative_prefetch_tsan
         COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/cmake/run_tsan.sh $<TARGET_FILE:test_speculative_prefetch_tsan>)
set_tests_properties(host_speculative_prefetch_tsan PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# Deliberate SPSC-contract-violation test (uses LockFreeRingBuffer as MPMC,
# which it is explicitly NOT designed for). Informational (always exits 0);
# the TSan variant is what actually proves the point.
add_executable(test_adversarial_contract_violation EXCLUDE_FROM_ALL tests/host/test_adversarial_contract_violation.cpp)
target_include_directories(test_adversarial_contract_violation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_adversarial_contract_violation PRIVATE cxx_std_20)
target_link_libraries(test_adversarial_contract_violation PRIVATE pthread)

add_executable(test_adversarial_contract_violation_tsan EXCLUDE_FROM_ALL tests/host/test_adversarial_contract_violation.cpp)
target_include_directories(test_adversarial_contract_violation_tsan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(test_adversarial_contract_violation_tsan PRIVATE cxx_std_20)
target_compile_options(test_adversarial_contract_violation_tsan PRIVATE -fsanitize=thread)
target_link_options(test_adversarial_contract_violation_tsan PRIVATE -fsanitize=thread)
target_link_libraries(test_adversarial_contract_violation_tsan PRIVATE pthread)

# ---------------------------------------------------------------------
# Host benchmark (prints timings; not run by ctest).
# ---------------------------------------------------------------------
add_executable(bench_paged_kv_cache benchmarks/host/bench_paged_kv_cache.cpp)
target_include_directories(bench_paged_kv_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(bench_paged_kv_cache PRIVATE cxx_std_20)
target_compile_options(bench_paged_kv_cache PRIVATE -O3)

# ---------------------------------------------------------------------
# CUDA targets (only with -DHEXCORE_BUILD_CUDA=ON, the default).
# ---------------------------------------------------------------------
if(HEXCORE_BUILD_CUDA)
    add_library(hexcore_cuda STATIC
        src/cuda/quant_layout.cu
        src/cuda/paged_attention_kernel.cu
    )
    target_include_directories(hexcore_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(hexcore_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_options(hexcore_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:
            --expt-relaxed-constexpr
            -lineinfo
            -Xptxas=-v
            -Xcompiler=-Wall,-Wextra
            $<$<CONFIG:Debug>:-G -O0>
            $<$<NOT:$<CONFIG:Debug>>:-O3>
        >
    )
    target_link_libraries(hexcore_cuda PUBLIC CUDA::cudart CUDA::cuda_driver)

    set(HEXCORE_TEST_SRC tests/test_phase_2_2.cpp)
    set_source_files_properties(${HEXCORE_TEST_SRC} PROPERTIES LANGUAGE CUDA)
    add_executable(test_phase_2_2 ${HEXCORE_TEST_SRC})
    target_link_libraries(test_phase_2_2 PRIVATE hexcore_cuda CUDA::cudart CUDA::cuda_driver)
    set_target_properties(test_phase_2_2 PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    target_compile_options(test_phase_2_2 PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
    )
    add_test(NAME phase_2_2_correctness COMMAND test_phase_2_2)
    set_tests_properties(phase_2_2_correctness PROPERTIES TIMEOUT 120)

    # GPU/CPU layout cross-check: the fix for the byte-layout risk flagged in
    # quant_layout.cuh's header comment (needs cuda_runtime.h / cuda_fp16.h).
    add_executable(test_layout_cross_check tests/cuda/test_layout_cross_check.cu)
    target_include_directories(test_layout_cross_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(test_layout_cross_check PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME cuda_host_layout_cross_check COMMAND test_layout_cross_check)
    set_tests_properties(cuda_host_layout_cross_check PROPERTIES TIMEOUT 60)

    # GPU numerics + guards + split-K vs an independent CPU reference
    # (tests/cuda/test_attention_numerics.cu). The timing section is skipped
    # under ctest via HEXCORE_SKIP_BENCH; run the binary directly for it.
    add_executable(test_attention_numerics tests/cuda/test_attention_numerics.cu)
    target_include_directories(test_attention_numerics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_attention_numerics PRIVATE hexcore_cuda CUDA::cudart CUDA::cuda_driver)
    set_target_properties(test_attention_numerics PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME cuda_attention_numerics COMMAND test_attention_numerics)
    set_tests_properties(cuda_attention_numerics PROPERTIES TIMEOUT 600 ENVIRONMENT "HEXCORE_SKIP_BENCH=1")

    # Direct quantizer test: round-trip vs the ORIGINAL input for every group size / head_dim / data pattern.
    # (The attention tests cannot catch a quantizer that packs wrong codes; this one does.)
    add_executable(test_quantize_roundtrip tests/cuda/test_quantize_roundtrip.cu)
    target_include_directories(test_quantize_roundtrip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_quantize_roundtrip PRIVATE hexcore_cuda CUDA::cudart CUDA::cuda_driver)
    set_target_properties(test_quantize_roundtrip PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME cuda_quantize_roundtrip COMMAND test_quantize_roundtrip)
    set_tests_properties(cuda_quantize_roundtrip PROPERTIES TIMEOUT 900)

    # HARD tests: randomized differential fuzz against an independent CPU reference (random block sizes,
    # GQA ratios, quant groups, layers, active subsets, -1 tails, poisoned memory, split counts), and the
    # fixed stress scenarios (concurrent streams, 512-slot batch, 64k context, extreme numerics, NaN
    # blast radius, illegal parameters). ctest runs a moderate dose; run the binary directly for more:
    #   ./test_attention_fuzz --cases 1000 --max-ctx 8192     ./test_attention_fuzz --soak-seconds 1800
    add_executable(test_attention_fuzz tests/cuda/test_attention_fuzz.cu)
    target_include_directories(test_attention_fuzz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_attention_fuzz PRIVATE hexcore_cuda CUDA::cudart CUDA::cuda_driver)
    set_target_properties(test_attention_fuzz PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME cuda_attention_fuzz COMMAND test_attention_fuzz --cases 60 --max-ctx 2048)
    set_tests_properties(cuda_attention_fuzz PROPERTIES TIMEOUT 1200)
    add_test(NAME cuda_attention_stress COMMAND test_attention_fuzz --stress)
    set_tests_properties(cuda_attention_stress PROPERTIES TIMEOUT 1800)

    # GPU benchmark (prints timing, not pass/fail; not run by ctest).
    add_executable(bench_paged_attention benchmarks/cuda/bench_paged_attention.cu)
    target_include_directories(bench_paged_attention PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(bench_paged_attention PRIVATE hexcore_cuda CUDA::cudart CUDA::cuda_driver)
    set_target_properties(bench_paged_attention PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

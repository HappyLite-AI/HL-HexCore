#!/usr/bin/env python3
"""tools/full_check.py -- run EVERY verification stage of this repository and print one table.

    python3 tools/full_check.py                    # everything this machine can run
    python3 tools/full_check.py --require-gpu      # GPU stages that cannot run count as FAILURES
    python3 tools/full_check.py --only host-asan,python-host
    python3 tools/full_check.py --deep --require-gpu   # the HARD run: long fuzz, soak, repeated flaky-hunting
    python3 tools/full_check.py --list

Stages
  host-asan        every tests/host/*.cpp (except one genuinely racy demo) under ASan+UBSan, -Wall -Wextra -Werror -pedantic
  host-racy-plain  the two deliberate-misuse demos in a normal build (must exit 0)
  host-tsan        thread-sensitive tests under ThreadSanitizer (must be race-free) and
                   test_concurrent_misuse (the race MUST be detected)
  host-clang       all host tests compile warning-free with clang++ (needs clang++)
  cmake-host       CMake configure/build/ctest with -DHEXCORE_BUILD_CUDA=OFF (needs cmake)
  python-host      pip install . + pytest tests/python (host bindings)
  cuda-numerics    GPU correctness vs CPU reference + guards + split-K + benchmark  (needs nvcc + GPU)
  cuda-memcheck    the same test under compute-sanitizer memcheck
  cuda-racecheck   the same test under compute-sanitizer racecheck
  cuda-layout      GPU/CPU byte-layout cross-check
  cuda-cmake       CMake with CUDA: build everything + ctest (phase_2_2, layout, numerics, host)
  cuda-bench       build (nvcc) + run benchmarks/cuda/bench_paged_attention (informational: exit code only)
  torch-ext        build the PyTorch CUDA extension and run tests/python/test_torch_ext_cuda.py

HARD stages (a light dose by default, full dose with --deep):
  mock-harness     the GPU fuzz harness itself, run on a CPU mock: clean run must pass and 9 deliberately
                   injected kernel bugs must each make it FAIL (proves the harness can catch errors)
  host-flaky-hunt  thread-sensitive tests repeated many times under TSan/ASan (4x, deep: 15x)
  host-fuzz-deep   (deep only) property fuzz at the full default 200,000 operations x3 seeds + ASan run
  host-libfuzzer   libFuzzer + ASan/UBSan on the allocator (30 s, deep: --fuzz-seconds, default 180)
  host-valgrind    leak/uninitialised-memory check of the single-threaded tests (needs valgrind)
  cuda-quantizer   INT4/INT2 quantizer vs the ORIGINAL input (all group sizes/head_dims/patterns), + sanitizers
  cuda-fuzz        randomized differential fuzz vs a CPU reference (60 cases, deep: 400, contexts to 8k)
  cuda-stress      concurrent streams, 512-slot batch, 64k context, extreme numerics, NaN blast radius,
                   rejection of ~25 illegal parameter sets
  cuda-fuzz-memcheck / cuda-fuzz-racecheck   the fuzz under compute-sanitizer (small cases)
  cuda-soak        (deep only) fresh random cases until --soak-minutes (default 10) have elapsed

A stage is PASS, FAIL or SKIP (with the reason). SKIP means "not verified", never "passed".
Full logs go to <repo>/full_check_logs/, a summary to <repo>/full_report.txt.
"""
import argparse
import concurrent.futures as cf
import glob
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGDIR = os.path.join(ROOT, "full_check_logs")
RACY = {"test_concurrent_misuse", "test_adversarial_contract_violation"}   # deliberate misuse demos
ASAN_EXCLUDE = {"test_adversarial_contract_violation"}   # genuinely racy; judged under TSan only
TSAN_CLEAN = ["test_speculative_prefetch", "test_extreme_concurrency_stress",
              "test_prometheus_exporter", "test_prometheus_hardening"]
NPROC = max(1, os.cpu_count() or 1)
DEEP = False            # set by --deep
SOAK_MINUTES = 10       # --soak-minutes
FUZZ_SECONDS = 180      # --fuzz-seconds (libFuzzer, deep mode)

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


class Skip(Exception):
    pass


def sh(cmd, timeout=600, env=None, cwd=ROOT):
    """Run a command (list or shell string). Returns (returncode, combined output)."""
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, capture_output=True, text=True,
                           timeout=timeout, env=env)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired as exc:
        return 124, f"TIMEOUT after {timeout}s\n{(exc.stdout or '')}"


def clip(out, head=6000, tail=6000):
    """Keep the START and the END of a long output. The first failures matter most: a run that stops after
    25 failures would otherwise lose them (only the tail was kept in an earlier version)."""
    if len(out) <= head + tail:
        return out
    return out[:head] + f"\n... [{len(out) - head - tail} characters omitted] ...\n" + out[-tail:]


def pip(py, args, timeout=900, env=None):
    """pip install that also works on PEP 668 ("externally managed") Pythons: retry with
    --break-system-packages only when pip says it is needed."""
    cmd = [py, "-m", "pip", "install", "-q", *args]
    rc, out = sh(cmd, timeout=timeout, env=env)
    if rc != 0 and "externally-managed-environment" in out:
        rc, out = sh(cmd + ["--break-system-packages"], timeout=timeout, env=env)
    return rc, out


def host_tests():
    return sorted(glob.glob(os.path.join(ROOT, "tests", "host", "test_*.cpp")))


def name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def need(tool, why=""):
    if shutil.which(tool) is None:
        raise Skip(f"{tool} not found{(' (' + why + ')') if why else ''}")


def gpu_info():
    """(compute_cap like '75', name) or raises Skip."""
    need("nvidia-smi", "no NVIDIA GPU/driver")
    rc, out = sh("nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader", timeout=30)
    if rc != 0 or not out.strip():
        raise Skip("nvidia-smi reports no GPU")
    name, cc = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    return cc.replace(".", ""), name


def need_cuda():
    need("nvcc", "CUDA toolkit not installed")
    return gpu_info()


def compile_all(sources, flags, outdir, extra_libs=("-pthread",)):
    """Compile many host tests in parallel. Returns {name: (ok, log)}."""
    os.makedirs(outdir, exist_ok=True)

    def one(src):
        n = name_of(src)
        cmd = ["g++", *flags, "-I" + os.path.join(ROOT, "include"), src, "-o", os.path.join(outdir, n), *extra_libs]
        rc, out = sh(cmd, timeout=600)
        return n, (rc == 0, out)

    with cf.ThreadPoolExecutor(max_workers=NPROC) as ex:
        return dict(ex.map(one, sources))


# ---------------------------------------------------------------- stages
def st_host_asan(log):
    need("g++")
    srcs = [s for s in host_tests() if name_of(s) not in ASAN_EXCLUDE]
    outdir = os.path.join("/tmp", "hexcore_fc_asan")
    flags = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O1", "-fsanitize=address,undefined",
             "-fno-omit-frame-pointer"]
    built = compile_all(srcs, flags, outdir)
    bad = []
    for s in srcs:
        n = name_of(s)
        ok, out = built[n]
        if not ok:
            bad.append(f"{n}: COMPILE FAILED"); log(f"--- {n} compile failed\n{out}"); continue
        args = ["42", "20000"] if n == "test_fuzz_paged_kv_cache" else []
        rc, out = sh([os.path.join(outdir, n), *args], timeout=280)
        log(f"[{'ok' if rc == 0 else 'FAIL'}] {n}" + ("" if rc == 0 else f"\n{out[-1500:]}"))
        if rc != 0:
            bad.append(f"{n}: exit {rc}")
    # the deliberate-misuse demos must still COMPILE under the same flags
    for s in host_tests():
        n = name_of(s)
        if n in ASAN_EXCLUDE:
            ok, out = compile_all([s], flags, outdir)[n]
            log(f"[{'ok' if ok else 'FAIL'}] {n} (compile only)")
            if not ok:
                bad.append(f"{n}: COMPILE FAILED")
    return bad, f"{len(srcs)} tests run under ASan+UBSan, {len(ASAN_EXCLUDE)} compile-checked"


def st_host_racy_plain(log):
    need("g++")
    bad = []
    for n in sorted(RACY):
        src = os.path.join(ROOT, "tests", "host", n + ".cpp")
        ok, out = compile_all([src], ["-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror"], "/tmp/hexcore_fc_plain")[n]
        if not ok:
            bad.append(f"{n}: compile failed"); log(out); continue
        rc, out = sh(os.path.join("/tmp/hexcore_fc_plain", n), timeout=120)
        log(f"[{'ok' if rc == 0 else 'FAIL'}] {n}")
        if rc != 0:
            bad.append(f"{n}: exit {rc}")
    return bad, "demos exit 0 in a normal build"


def _tsan_fatal(out):
    return "FATAL: ThreadSanitizer" in out or "unexpected memory mapping" in out


def run_tsan(binary):
    """Run a TSan binary. Returns (rc, output, blocked). `blocked` = ThreadSanitizer itself could not
    start in this environment (a known problem with high-entropy ASLR / sandboxed kernels:
    "unexpected memory mapping"); that says nothing about the code under test, so it is retried
    (the address layout is random) and finally with ASLR disabled via setarch, before giving up."""
    rc, out = sh(binary, timeout=200)
    for _ in range(3):
        if not _tsan_fatal(out):
            return rc, out, False
        rc, out = sh(binary, timeout=200)
    if _tsan_fatal(out) and shutil.which("setarch"):
        rc, out = sh(["setarch", os.uname().machine, "-R", binary], timeout=200)
    return rc, out, _tsan_fatal(out)


def st_host_tsan(log):
    need("g++")
    flags = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O1", "-fsanitize=thread"]
    names = TSAN_CLEAN + ["test_concurrent_misuse"]
    srcs = [os.path.join(ROOT, "tests", "host", n + ".cpp") for n in names]
    # test_concurrent_misuse intentionally has no -Werror requirement issues, same flags are fine
    built = compile_all(srcs, flags, "/tmp/hexcore_fc_tsan")
    bad, blocked = [], []
    for n in names:
        ok, out = built[n]
        if not ok:
            bad.append(f"{n}: compile failed"); log(out); continue
        rc, out, is_blocked = run_tsan(os.path.join("/tmp/hexcore_fc_tsan", n))
        if is_blocked:
            blocked.append(n)
            log(f"[BLOCKED] {n}: ThreadSanitizer cannot start in this environment:\n{out[-600:]}")
            continue
        raced = "WARNING: ThreadSanitizer" in out
        if n == "test_concurrent_misuse":
            good = raced                       # the whole point: TSan must DETECT this race
            log(f"[{'ok' if good else 'FAIL'}] {n}: race {'detected (expected)' if raced else 'NOT detected'}")
            if not good:
                bad.append(f"{n}: TSan did not detect the deliberate race")
                log(out[-800:])
        else:
            good = (rc == 0 and not raced)
            log(f"[{'ok' if good else 'FAIL'}] {n}: exit {rc}, races={'yes' if raced else 'no'}")
            if not good:
                bad.append(f"{n}: exit {rc}, race reported={raced}")
                log(out[-1500:])
    if blocked and len(blocked) == len(names) and not bad:
        raise Skip("ThreadSanitizer cannot run in this environment (unexpected memory mapping / ASLR); "
                   "NOT verified here, run it on another machine or CI")
    if blocked:
        bad.append(f"{len(blocked)} test(s) could not run under TSan in this environment: {', '.join(blocked)}")
    return bad, f"{len(TSAN_CLEAN)} race-free + 1 deliberate race detected"


def st_host_clang(log):
    need("clang++", "install clang")
    bad = []
    for s in host_tests():
        n = name_of(s)
        rc, out = sh(["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fsyntax-only",
                      "-I" + os.path.join(ROOT, "include"), s], timeout=300)
        if rc != 0:
            bad.append(n); log(f"--- {n}\n{out[-1200:]}")
    log(f"{len(host_tests()) - len(bad)}/{len(host_tests())} compile clean")
    return bad, "all host tests clean under clang++ -Werror -pedantic"


def st_cmake_host(log):
    need("cmake")
    b = os.path.join("/tmp", "hexcore_fc_cmake_host")
    shutil.rmtree(b, ignore_errors=True)
    for cmd, t in ((["cmake", "-S", ROOT, "-B", b, "-DHEXCORE_BUILD_CUDA=OFF"], 120),
                   (["cmake", "--build", b, "-j", str(NPROC)], 900),
                   (["cmake", "--build", b, "--target", "test_speculative_prefetch_tsan", "-j", str(NPROC)], 300)):
        rc, out = sh(cmd, timeout=t)
        log(out[-800:])
        if rc != 0:
            return [f"{' '.join(cmd[:3])}: exit {rc}"], "cmake step failed"
    rc, out = sh(["ctest", "--test-dir", b, "--output-on-failure", "-j1"], timeout=900)
    log(out[-2500:])
    m = re.search(r"\d+% tests passed.*out of \d+", out)
    skipped = re.findall(r"\d+ - (\S+) \(Skipped\)|Test\s+#\d+: (\S+) \.+\*+Skipped", out)
    note = (m.group(0) if m else "ctest finished") + (f" ({len(skipped)} SKIPPED, not verified)" if skipped else "")
    return ([] if rc == 0 else [f"ctest exit {rc}"]), note


def st_python_host(log):
    py = sys.executable
    rc, out = pip(py, ["pybind11", "pytest", "setuptools", "wheel"], timeout=300)
    if rc != 0:
        log(out[-1500:])
        return ["pip install of build deps failed"], out[-200:]
    rc, out = pip(py, ["--force-reinstall", "--no-deps", ROOT])
    log(out[-1500:])
    if rc != 0:
        return ["pip install . failed"], "host extension did not build"
    # run from a neutral directory so the INSTALLED package (not the source tree) is what is tested
    rc, out = sh([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(ROOT, "tests", "python")],
                 timeout=600, cwd="/tmp")
    log(out[-1500:])
    m = re.search(r"(\d+ passed.*)", out)
    return ([] if rc == 0 else [f"pytest exit {rc}"]), (m.group(1) if m else "pytest finished")


def _nvcc_numerics(cc, out_bin):
    cmd = (f"nvcc -std=c++17 -O2 -arch=sm_{cc} -I{ROOT}/include {ROOT}/tests/cuda/test_attention_numerics.cu "
           f"{ROOT}/src/cuda/paged_attention_kernel.cu {ROOT}/src/cuda/quant_layout.cu "
           f"-L/usr/local/cuda/lib64/stubs -lcuda -o {out_bin}")
    return sh(cmd, timeout=900)


def _numerics_bin(log):
    cc, name = need_cuda()
    out_bin = "/tmp/hexcore_fc_numerics"
    if not os.path.exists(out_bin):
        rc, out = _nvcc_numerics(cc, out_bin)
        log(out[-3000:])
        if rc != 0:
            raise RuntimeError("nvcc build of test_attention_numerics failed")
    return out_bin, cc, name


def st_cuda_numerics(log):
    try:
        b, cc, name = _numerics_bin(log)
    except RuntimeError as e:
        return [str(e)], "build failed"
    rc, out = sh(b, timeout=900)
    log(out[-6000:])
    m = re.search(r"(OK|FAILED): (\d+) checks, (\d+) failures", out)
    return ([] if rc == 0 else [f"exit {rc}"]), f"{name} sm_{cc}: " + (m.group(0) if m else "no summary line")


def _sanitizer(tool, log):
    need("compute-sanitizer", "part of the CUDA toolkit")
    try:
        b, cc, name = _numerics_bin(log)
    except RuntimeError as e:
        return [str(e)], "build failed"
    env = dict(os.environ, HEXCORE_SKIP_BENCH="1", HEXCORE_SHORT_LONG_CTX="1")   # sanitizers are ~100x slower
    rc, out = sh(f"compute-sanitizer --tool {tool} --error-exitcode 9 {b}", timeout=2400, env=env)
    log(out[-3000:])
    m = re.search(r"(ERROR SUMMARY: \d+ errors|RACECHECK SUMMARY: .*)", out)
    return ([] if rc == 0 else [f"{tool} exit {rc}"]), (m.group(1) if m else "no summary line")


def st_cuda_memcheck(log):
    return _sanitizer("memcheck", log)


def st_cuda_racecheck(log):
    return _sanitizer("racecheck", log)


def st_cuda_layout(log):
    cc, name = need_cuda()
    out_bin = "/tmp/hexcore_fc_layout"
    cmd = (f"nvcc -std=c++17 -O2 -arch=sm_{cc} -I{ROOT}/include {ROOT}/tests/cuda/test_layout_cross_check.cu "
           f"{ROOT}/src/cuda/quant_layout.cu {ROOT}/src/cuda/paged_attention_kernel.cu "
           f"-L/usr/local/cuda/lib64/stubs -lcuda -o {out_bin}")
    rc, out = sh(cmd, timeout=900)
    log(out[-3000:])
    if rc != 0:
        return ["nvcc build failed"], "build failed"
    rc, out = sh(out_bin, timeout=300)
    log(out[-3000:])
    return ([] if rc == 0 else [f"exit {rc}"]), (out.strip().splitlines() or ["no output"])[-1]


_CMAKE_CUDA_DIR = "/tmp/hexcore_fc_cmake_cuda"


def st_cuda_cmake(log):
    need("cmake")
    cc, name = need_cuda()
    shutil.rmtree(_CMAKE_CUDA_DIR, ignore_errors=True)
    for cmd, t in ((["cmake", "-S", ROOT, "-B", _CMAKE_CUDA_DIR, f"-DCMAKE_CUDA_ARCHITECTURES={cc}"], 300),
                   (["cmake", "--build", _CMAKE_CUDA_DIR, "-j", str(NPROC)], 2400),
                   # ctest also registers the TSan variant, which is EXCLUDE_FROM_ALL: build it or it is "Not Run"
                   (["cmake", "--build", _CMAKE_CUDA_DIR, "--target", "test_speculative_prefetch_tsan", "-j", str(NPROC)], 600)):
        rc, out = sh(cmd, timeout=t)
        log(out[-3000:])
        if rc != 0:
            return [f"{' '.join(cmd[:3])}: exit {rc}"], "cmake step failed"
    rc, out = sh(["ctest", "--test-dir", _CMAKE_CUDA_DIR, "--output-on-failure", "-j1"], timeout=2400)
    log(out[-4000:])
    m = re.search(r"\d+% tests passed.*out of \d+", out)
    skipped = re.findall(r"\d+ - (\S+) \(Skipped\)|Test\s+#\d+: (\S+) \.+\*+Skipped", out)
    note = (m.group(0) if m else "ctest finished") + (f" ({len(skipped)} SKIPPED, not verified)" if skipped else "")
    return ([] if rc == 0 else [f"ctest exit {rc}"]), note


def st_cuda_bench(log):
    cc, name = need_cuda()
    out_bin = "/tmp/hexcore_fc_bench"
    cmd = (f"nvcc -std=c++17 -O2 -arch=sm_{cc} -I{ROOT}/include {ROOT}/benchmarks/cuda/bench_paged_attention.cu "
           f"{ROOT}/src/cuda/paged_attention_kernel.cu {ROOT}/src/cuda/quant_layout.cu "
           f"-L/usr/local/cuda/lib64/stubs -lcuda -o {out_bin}")
    rc, out = sh(cmd, timeout=900)
    log(out[-3000:])
    if rc != 0:
        return ["nvcc build of bench_paged_attention failed"], "build failed"
    rc, out = sh(out_bin, timeout=900)
    log(out[-3000:])
    return ([] if rc == 0 else [f"exit {rc}"]), "ran (timings are informational; read the log)"


def st_torch_ext(log):
    py = sys.executable
    rc, out = sh([py, "-c", "import torch,sys;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"], timeout=120)
    if rc != 0:
        raise Skip("torch not installed")
    if not out.strip().endswith("True"):
        raise Skip(f"torch has no usable CUDA GPU ({out.strip()})")
    cc, name = need_cuda()
    env = dict(os.environ, HEXCORE_BUILD_CUDA="1", TORCH_CUDA_ARCH_LIST=f"{cc[:-1]}.{cc[-1]}")
    pip(py, ["pybind11", "pytest", "setuptools", "wheel", "ninja"], timeout=300)
    rc, out = pip(py, ["--force-reinstall", "--no-deps", "--no-build-isolation", ROOT], timeout=2400, env=env)
    log(out[-5000:])
    if rc != 0:
        return ["torch extension build failed (see log)"], "build failed"
    env2 = dict(os.environ, HEXCORE_REQUIRE_CUDA_EXT="1")
    rc, out = sh([py, "-m", "pytest", "-v", "-p", "no:cacheprovider",
                  os.path.join(ROOT, "tests", "python", "test_torch_ext_cuda.py")], timeout=900, env=env2, cwd="/tmp")
    log(out[-4000:])
    m = re.search(r"(\d+ passed.*|\d+ failed.*)", out)
    return ([] if rc == 0 else [f"pytest exit {rc}"]), (m.group(1) if m else "pytest finished")



# ------------------------------------------------------------------ HARD stages
def find_cuda_include():
    """Directory holding cuda_runtime.h / cuda_fp16.h (needed to compile the harness against the CPU mock)."""
    cands = [os.environ.get("HEXCORE_CUDA_INCLUDE", ""), "/usr/local/cuda/include",
             "/usr/local/cuda/targets/x86_64-linux/include", "/tmp/cuda/include"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "cuda_runtime.h")) and os.path.exists(os.path.join(c, "cuda_fp16.h")):
            return c
    raise Skip("CUDA headers (cuda_runtime.h, cuda_fp16.h) not found; set HEXCORE_CUDA_INCLUDE")


def st_mock_harness(log):
    need("g++")
    inc = find_cuda_include()
    exe = "/tmp/hexcore_fc_fuzz_mock"
    rc, out = sh(["g++", "-std=c++17", "-O2", "-x", "c++", "-I" + inc, "-I" + os.path.join(ROOT, "include"),
                  os.path.join(ROOT, "tests", "cuda", "test_attention_fuzz.cu"),
                  os.path.join(ROOT, "tools", "mock_cuda", "mock_cuda.cpp"), "-o", exe], timeout=900)
    if rc != 0:
        log(out[-2500:])
        raise Skip("could not build the harness against the CPU mock with these CUDA headers (see log); "
                   "the harness is NOT verified on this machine")
    bad = []
    cases = "120" if DEEP else "40"
    rc, out = sh([exe, "--cases", cases, "--max-ctx", "1024"], timeout=1800)
    log(f"[clean mock] exit {rc}: {out.strip().splitlines()[-1] if out.strip() else ''}")
    if rc != 0:
        bad.append("harness FAILS against a correct mock (harness bug)")
        log(out[-2500:])
    if DEEP:
        rc, out = sh([exe, "--stress"], timeout=3600)
        log(f"[clean mock --stress] exit {rc}: {out.strip().splitlines()[-1] if out.strip() else ''}")
        if rc != 0:
            bad.append("--stress FAILS against a correct mock (harness bug)")
            log(out[-2500:])
    # the direct quantizer test must pass on a correct mock and catch the quantizer bugs (6, 10 = the original
    # T4 bug, 11), run before the fuzz bug loop below
    qexe = "/tmp/hexcore_fc_quant_mock"
    rcq, outq = sh(["g++", "-std=c++17", "-O2", "-x", "c++", "-I" + inc, "-I" + os.path.join(ROOT, "include"),
                    os.path.join(ROOT, "tests", "cuda", "test_quantize_roundtrip.cu"),
                    os.path.join(ROOT, "tools", "mock_cuda", "mock_cuda.cpp"), "-o", qexe], timeout=900)
    if rcq != 0:
        log(outq[-1500:])
        bad.append("quantizer test did not build against the mock")
    else:
        rcq, outq = sh([qexe, "--quick"], timeout=900)
        log(f"[quantizer test, clean mock] exit {rcq}")
        if rcq != 0:
            bad.append("quantizer test FAILS against a correct mock (test bug)"); log(outq[-1500:])
        for qb in (6, 10, 11):
            rcb, _ = sh([qexe, "--quick"], timeout=900, env=dict(os.environ, HEXCORE_MOCK_BUG=str(qb)))
            log(f"[quantizer test, injected bug {qb}] {'FAILED as it should' if rcb != 0 else 'DID NOT NOTICE the bug'}")
            if rcb == 0:
                bad.append(f"quantizer bug {qb} not detected by the quantizer test")
    undetected = []
    for b in range(1, 10):
        env = dict(os.environ, HEXCORE_MOCK_BUG=str(b))
        rc, out = sh([exe, "--cases", "40", "--max-ctx", "512"], timeout=900, env=env)
        detected = (rc != 0)
        log(f"[injected bug {b}] harness {'FAILED as it should' if detected else 'DID NOT NOTICE the bug'}")
        if not detected:
            undetected.append(b)
    if undetected:
        bad.append(f"injected bugs not detected: {undetected}")
    return bad, "clean runs pass; 9/9 fuzz bugs and 3/3 quantizer bugs detected" if not bad else "see log"


def _repeat_runs(binary, n, is_tsan=False, must_race=False):
    """Run `binary` n times. Returns (failed_runs, blocked, last_output)."""
    failed, last = 0, ""
    for _ in range(n):
        if is_tsan:
            rc, out, blocked = run_tsan(binary)
            if blocked:
                return failed, True, out
            raced = "WARNING: ThreadSanitizer" in out
            ok = (raced if must_race else (rc == 0 and not raced))
        else:
            rc, out = sh(binary, timeout=300)
            ok = (rc == 0)
        if not ok:
            failed += 1
            last = out
    return failed, False, last


def st_host_flaky_hunt(log):
    need("g++")
    reps = 15 if DEEP else 4
    bad = []
    base = ["-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pedantic"]
    jobs = [("tsan", "-fsanitize=thread", TSAN_CLEAN + ["test_concurrent_misuse"]),
            ("asan", "-fsanitize=address,undefined", ["test_extreme_concurrency_stress", "test_speculative_prefetch",
                                                      "test_prometheus_exporter", "test_prometheus_hardening",
                                                      "test_concurrent_misuse", "test_fault_tolerance"])]
    blocked_tsan = False
    for tag, san, names in jobs:
        srcs = [os.path.join(ROOT, "tests", "host", n + ".cpp") for n in names]
        built = compile_all(srcs, base + [san], f"/tmp/hexcore_fc_flaky_{tag}")
        for n in names:
            ok, out = built[n]
            if not ok:
                bad.append(f"{n} ({tag}): compile failed"); log(out[-800:]); continue
            binary = os.path.join(f"/tmp/hexcore_fc_flaky_{tag}", n)
            failed, blocked, last = _repeat_runs(binary, reps, is_tsan=(tag == "tsan"), must_race=(n == "test_concurrent_misuse" and tag == "tsan"))
            if blocked:
                blocked_tsan = True
                log(f"[BLOCKED] {n} ({tag}): ThreadSanitizer cannot start here"); continue
            log(f"[{'ok' if failed == 0 else 'FLAKY'}] {n} ({tag}): {reps - failed}/{reps} runs good")
            if failed:
                bad.append(f"{n} ({tag}): {failed}/{reps} runs failed")
                log(last[-1200:])
    if blocked_tsan and not bad:
        log("note: TSan part could not run in this environment (not verified); ASan part passed")
    return bad, f"{reps} repetitions each under TSan and ASan" + (" (TSan blocked here)" if blocked_tsan else "")


def st_host_fuzz_deep(log):
    if not DEEP:
        raise Skip("deep mode only (run with --deep)")
    need("g++")
    src = os.path.join(ROOT, "tests", "host", "test_fuzz_paged_kv_cache.cpp")
    bad = []
    o2 = "/tmp/hexcore_fc_fuzz_o2"
    rc, out = sh(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(ROOT, "include"), src, "-o", o2, "-pthread"], timeout=600)
    if rc != 0:
        return ["compile failed"], out[-300:]
    for seed in ("1", "20260101", "987654321"):
        rc, out = sh([o2, seed, "200000"], timeout=2400)
        log(f"[-O2 seed {seed}, 200000 ops] exit {rc}: {out.strip().splitlines()[-1] if out.strip() else ''}")
        if rc != 0:
            bad.append(f"seed {seed}: exit {rc}"); log(out[-1500:])
    asan = "/tmp/hexcore_fc_fuzz_asan"
    rc, out = sh(["g++", "-std=c++20", "-O1", "-g", "-fsanitize=address,undefined", "-I" + os.path.join(ROOT, "include"), src, "-o", asan, "-pthread"], timeout=600)
    if rc == 0:
        rc, out = sh([asan, "4242", "100000"], timeout=3000)
        log(f"[ASan+UBSan seed 4242, 100000 ops] exit {rc}: {out.strip().splitlines()[-1] if out.strip() else ''}")
        if rc != 0:
            bad.append(f"ASan run: exit {rc}"); log(out[-1500:])
    return bad, "3 seeds x 200,000 ops (-O2) + 100,000 ops under ASan+UBSan"


def st_host_libfuzzer(log):
    need("clang++", "install clang")
    exe = "/tmp/hexcore_fc_libfuzzer"
    rc, out = sh(["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-g", "-O1", "-fsanitize=fuzzer,address,undefined",
                  "-I" + os.path.join(ROOT, "include"), os.path.join(ROOT, "fuzz", "fuzz_paged_kv_cache.cpp"), "-o", exe], timeout=600)
    if rc != 0:
        log(out[-2000:])
        raise Skip("libFuzzer is not available in this clang installation (see log); NOT verified")
    seconds = FUZZ_SECONDS if DEEP else 30
    corpus = "/tmp/hexcore_fc_corpus"
    os.makedirs(corpus, exist_ok=True)
    rc, out = sh([exe, f"-max_total_time={seconds}", "-max_len=512", corpus], timeout=seconds + 300)
    log(out[-1500:])
    done = re.search(r"Done (\d+) runs in (\d+) second", out)
    bad = []
    if rc != 0 or "ERROR: " in out:
        bad.append(f"libFuzzer exit {rc}" + (" (crash/sanitizer error)" if "ERROR: " in out else ""))
    return bad, (f"{done.group(1)} executions in {done.group(2)} s, no crash" if done else "finished")


def st_host_valgrind(log):
    need("valgrind", "apt-get install valgrind")
    need("g++")
    names = ["test_paged_kv_cache", "test_copy_on_write", "test_lru_eviction", "test_metrics", "test_layout_consistency",
             "test_admission_watermark", "test_exceptions_and_metrics", "test_overflow_regression"]
    if DEEP:
        names += ["test_fault_tolerance", "test_combinatorial_stress", "test_adversarial_boundaries", "test_extreme_boundary_attacks"]
    srcs = [os.path.join(ROOT, "tests", "host", n + ".cpp") for n in names]
    built = compile_all(srcs, ["-std=c++20", "-O1", "-g"], "/tmp/hexcore_fc_valgrind")
    bad = []
    for n in names:
        ok, out = built[n]
        if not ok:
            bad.append(f"{n}: compile failed"); log(out[-500:]); continue
        rc, out = sh(["valgrind", "-q", "--leak-check=full", "--errors-for-leak-kinds=definite,indirect",
                      "--error-exitcode=9", os.path.join("/tmp/hexcore_fc_valgrind", n)], timeout=900)
        log(f"[{'ok' if rc == 0 else 'FAIL'}] {n}" + ("" if rc == 0 else f"\n{out[-1500:]}"))
        if rc != 0:
            bad.append(f"{n}: valgrind exit {rc}")
    return bad, f"{len(names)} tests: 0 errors, 0 leaks"


def _nvcc_build(cc, src_rel, out_bin, extra=()):
    src = os.path.join(ROOT, src_rel)
    deps = [src, os.path.join(ROOT, "src/cuda/paged_attention_kernel.cu"), os.path.join(ROOT, "src/cuda/quant_layout.cu")]
    if os.path.exists(out_bin) and os.path.getmtime(out_bin) > max(os.path.getmtime(p) for p in deps):
        return 0, ""
    cmd = (f"nvcc -std=c++17 -O2 -arch=sm_{cc} -I{ROOT}/include {src} {deps[1]} {deps[2]} "
           f"-L/usr/local/cuda/lib64/stubs -lcuda -o {out_bin}")
    return sh(cmd, timeout=1200)


def _fuzz_bin(log):
    cc, name = need_cuda()
    out_bin = "/tmp/hexcore_fc_fuzz"
    rc, out = _nvcc_build(cc, "tests/cuda/test_attention_fuzz.cu", out_bin)
    if rc != 0:
        log(out[-3000:])
        raise RuntimeError("nvcc build of test_attention_fuzz failed")
    return out_bin, cc, name


def _summarize(out):
    m = re.search(r"(OK|FAILED): (\d+) checks, (\d+) failures", out)
    r = re.search(r"(\d+) random case\(s\) run", out)
    return ((r.group(0) + "; ") if r else "") + (m.group(0) if m else "no summary line")


def st_cuda_quantizer(log):
    cc, name = need_cuda()
    out_bin = "/tmp/hexcore_fc_quant"
    src = os.path.join(ROOT, "tests/cuda/test_quantize_roundtrip.cu")
    ql = os.path.join(ROOT, "src/cuda/quant_layout.cu")
    if not (os.path.exists(out_bin) and os.path.getmtime(out_bin) > max(os.path.getmtime(src), os.path.getmtime(ql))):
        rc, out = sh(f"nvcc -std=c++17 -O2 -arch=sm_{cc} -I{ROOT}/include {src} {ql} -o {out_bin}", timeout=900)
        log(out[-3000:])
        if rc != 0:
            return ["nvcc build of test_quantize_roundtrip failed"], "build failed"
    bad = []
    rc, out = sh([out_bin], timeout=1800)
    log(out[-4000:])
    summary = _summarize(out)
    if rc != 0:
        bad.append(f"round-trip test exit {rc}")
    for tool in ("memcheck", "racecheck"):
        if shutil.which("compute-sanitizer"):
            rc2, out2 = sh(f"compute-sanitizer --tool {tool} --error-exitcode 9 {out_bin} --quick", timeout=3000)
            log(f"[{tool}] exit {rc2}: " + (out2.strip().splitlines()[-1] if out2.strip() else ""))
            if rc2 != 0:
                bad.append(f"{tool} exit {rc2}"); log(out2[-1500:])
    return bad, f"{name}: " + summary


def st_cuda_fuzz(log):
    try:
        b, cc, name = _fuzz_bin(log)
    except RuntimeError as e:
        return [str(e)], "build failed"
    cases, ctx = ("400", "8192") if DEEP else ("60", "2048")
    rc, out = sh([b, "--cases", cases, "--max-ctx", ctx], timeout=7200)
    log(clip(out))
    return ([] if rc == 0 else [f"exit {rc}"]), f"{name}: " + _summarize(out)


def st_cuda_stress(log):
    try:
        b, cc, name = _fuzz_bin(log)
    except RuntimeError as e:
        return [str(e)], "build failed"
    rc, out = sh([b, "--stress"], timeout=7200)
    log(clip(out))
    return ([] if rc == 0 else [f"exit {rc}"]), f"{name}: " + _summarize(out)


def _fuzz_sanitizer(tool, cases, ctx, log):
    need("compute-sanitizer", "part of the CUDA toolkit")
    try:
        b, cc, name = _fuzz_bin(log)
    except RuntimeError as e:
        return [str(e)], "build failed"
    rc, out = sh(f"compute-sanitizer --tool {tool} --error-exitcode 9 {b} --cases {cases} --max-ctx {ctx} --seed 3", timeout=7200)
    log(clip(out, 4000, 3000))
    m = re.search(r"(ERROR SUMMARY: \d+ errors|RACECHECK SUMMARY: .*)", out)
    return ([] if rc == 0 else [f"{tool} exit {rc}"]), (m.group(1) if m else "no summary line")


def st_cuda_fuzz_memcheck(log):
    return _fuzz_sanitizer("memcheck", 30 if DEEP else 10, 256, log)


def st_cuda_fuzz_racecheck(log):
    return _fuzz_sanitizer("racecheck", 20 if DEEP else 6, 128, log)


def st_cuda_soak(log):
    if not DEEP:
        raise Skip("deep mode only (run with --deep; length set by --soak-minutes)")
    try:
        b, cc, name = _fuzz_bin(log)
    except RuntimeError as e:
        return [str(e)], "build failed"
    secs = int(SOAK_MINUTES * 60)
    rc, out = sh([b, "--soak-seconds", str(secs), "--seed", "1000"], timeout=secs + 1800)
    log(clip(out))
    return ([] if rc == 0 else [f"exit {rc}"]), f"{name}, {SOAK_MINUTES:g} min soak: " + _summarize(out)


STAGES = [
    ("host-asan", st_host_asan, False),
    ("host-racy-plain", st_host_racy_plain, False),
    ("host-tsan", st_host_tsan, False),
    ("host-clang", st_host_clang, False),
    ("cmake-host", st_cmake_host, False),
    ("python-host", st_python_host, False),
    ("mock-harness", st_mock_harness, False),
    ("host-flaky-hunt", st_host_flaky_hunt, False),
    ("host-fuzz-deep", st_host_fuzz_deep, False),
    ("host-libfuzzer", st_host_libfuzzer, False),
    ("host-valgrind", st_host_valgrind, False),
    ("cuda-numerics", st_cuda_numerics, True),
    ("cuda-memcheck", st_cuda_memcheck, True),
    ("cuda-racecheck", st_cuda_racecheck, True),
    ("cuda-layout", st_cuda_layout, True),
    ("cuda-cmake", st_cuda_cmake, True),
    ("cuda-bench", st_cuda_bench, True),
    ("torch-ext", st_torch_ext, True),
    ("cuda-quantizer", st_cuda_quantizer, True),
    ("cuda-fuzz", st_cuda_fuzz, True),
    ("cuda-stress", st_cuda_stress, True),
    ("cuda-fuzz-memcheck", st_cuda_fuzz_memcheck, True),
    ("cuda-fuzz-racecheck", st_cuda_fuzz_racecheck, True),
    ("cuda-soak", st_cuda_soak, True),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated stage names")
    ap.add_argument("--skip", help="comma-separated stage names to skip")
    ap.add_argument("--require-gpu", action="store_true", help="GPU stages that SKIP count as FAIL")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--deep", action="store_true", help="HARD mode: long fuzz/soak, 15x flaky-hunt, bigger GPU fuzz")
    ap.add_argument("--soak-minutes", type=float, default=10.0, help="length of the GPU soak in --deep mode")
    ap.add_argument("--fuzz-seconds", type=int, default=180, help="libFuzzer duration in --deep mode")
    a = ap.parse_args()
    global DEEP, SOAK_MINUTES, FUZZ_SECONDS
    DEEP, SOAK_MINUTES, FUZZ_SECONDS = a.deep, a.soak_minutes, a.fuzz_seconds
    if a.list:
        for n, _, gpu in STAGES:
            print(f"{n:16s} {'(GPU)' if gpu else ''}")
        return 0
    only = set(a.only.split(",")) if a.only else None
    skip = set(a.skip.split(",")) if a.skip else set()
    os.makedirs(LOGDIR, exist_ok=True)
    results = []
    for name, fn, gpu in STAGES:
        if (only and name not in only) or name in skip:
            continue
        lines = []
        t0 = time.time()
        print(f"\n===== {name} =====", flush=True)
        try:
            bad, note = fn(lambda s: (lines.append(s), print(s, flush=True)))
            status = PASS if not bad else FAIL
            detail = note if not bad else "; ".join(bad[:4]) + (f" (+{len(bad) - 4} more)" if len(bad) > 4 else "")
        except Skip as e:
            status, detail = (FAIL, f"required but unavailable: {e}") if (a.require_gpu and gpu) else (SKIP, str(e))
        except Exception as e:  # a bug in this driver or an unexpected environment problem must be visible
            status, detail = FAIL, f"driver error: {type(e).__name__}: {e}"
        dt = time.time() - t0
        with open(os.path.join(LOGDIR, name + ".log"), "w") as f:
            f.write("\n".join(lines))
        results.append((name, status, dt, detail))
        print(f"-> {status} ({dt:.0f}s) {detail}", flush=True)

    width = max(len(r[0]) for r in results) if results else 10
    table = ["", "=" * 78, "HEXCORE FULL CHECK", "=" * 78]
    for name, status, dt, detail in results:
        table.append(f"{status:4s}  {name:{width}s}  {dt:6.0f}s  {detail}")
    npass = sum(1 for r in results if r[1] == PASS)
    nfail = sum(1 for r in results if r[1] == FAIL)
    nskip = sum(1 for r in results if r[1] == SKIP)
    table.append("-" * 78)
    table.append(f"{npass} passed, {nfail} failed, {nskip} skipped (SKIP = NOT verified)")
    text = "\n".join(table)
    print(text)
    with open(os.path.join(ROOT, "full_report.txt"), "w") as f:
        f.write(text + "\n")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())

#!/bin/sh
# cmake/run_tsan.sh <tsan-binary> [args...]
#
# Runs a ThreadSanitizer binary and distinguishes "the code under test failed" from "ThreadSanitizer
# itself could not start here". The latter is a known environment problem (kernels with high-entropy
# ASLR: "FATAL: ThreadSanitizer: unexpected memory mapping"), is random per run, and says nothing
# about the code, so it is retried, then retried with ASLR disabled (setarch -R). If TSan still cannot
# start, this exits 77, which ctest reports as SKIPPED (SKIP_RETURN_CODE 77), never as a pass.
bin="$1"; shift

fatal() { case "$1" in *"FATAL: ThreadSanitizer"*|*"unexpected memory mapping"*) return 0;; esac; return 1; }

i=0
while [ "$i" -lt 4 ]; do
    out=$("$bin" "$@" 2>&1); rc=$?
    if ! fatal "$out"; then printf '%s\n' "$out"; exit "$rc"; fi
    i=$((i + 1))
done
if command -v setarch >/dev/null 2>&1; then
    out=$(setarch "$(uname -m)" -R "$bin" "$@" 2>&1); rc=$?
    if ! fatal "$out"; then printf '%s\n' "$out"; exit "$rc"; fi
fi
printf '%s\n' "$out"
echo "ThreadSanitizer cannot start in this environment (unexpected memory mapping); test SKIPPED, NOT verified here."
exit 77

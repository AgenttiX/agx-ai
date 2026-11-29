#!/usr/bin/env bash
# Run the linters and type checkers of PTPlot.
# This is based on the corresponding script of PTtools.
#
# All checks are run even if some of them fail.
# Exit code:
# - 0 if all checks pass
# - the exit code of the failed check if exactly one check fails
# - 100 if multiple checks fail
# - 64 for invalid command-line arguments
set -u

MULTIPLE_FAILED=100

usage() {
  cat <<EOF
Usage: $0 [-f|--fast] [--vllm] [-h|--help]

Run pyrefly check, pyrefly coverage check, ruff check and the documentation lint (pttools.docs.lint).

Options:
  -f, --fast  Skip the documentation lint, which is significantly slower than the other checks.
  --vllm      Also type-check agx_ai/vllm against vLLM and Triton (the vllm extra), in the separate environment
              .venv-vllm, as the vllm extra conflicts with the openvino extra (several GB at the first run).
  -h, --help  Show this help.

Exit code: 0 if all checks pass, the exit code of the failed check if exactly one check fails,
and ${MULTIPLE_FAILED} if multiple checks fail.
EOF
}

# This project does not have Sphinx configured, so fast lint is always enabled.
FAST=true
# FAST=false
VLLM=false
for arg in "$@"; do
  case "${arg}" in
    -f|--fast) FAST=true ;;
    --vllm) VLLM=true ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: ${arg}" >&2; usage >&2; exit 64 ;;
  esac
done

cd "$(dirname "$0")" || exit 1

FAILED=()
LAST_CODE=0

run() {
  echo "=== $* ==="
  "$@"
  local code=$?
  if [ "${code}" -ne 0 ]; then
    echo "=== FAILED with exit code ${code}: $* ===" >&2
    FAILED+=("$* (exit code ${code})")
    LAST_CODE=${code}
  fi
  echo
}

# The openvino extra provides the dependencies of the converters in agx_ai/openvino for the type checks.
run uv run --extra openvino pyrefly check
run uv run --extra openvino pyrefly coverage check
run uv run --extra openvino ruff check
# The code that runs in the vLLM images, against vLLM and Triton (the vllm extra conflicts with the openvino extra).
if [ "${VLLM}" = true ]; then
  run env UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --extra vllm pyrefly check agx_ai/vllm
fi
if [ "${FAST}" = false ]; then
  run uv run python -m pttools.docs.lint
fi

if [ "${#FAILED[@]}" -eq 0 ]; then
  echo "All checks passed."
  exit 0
fi

echo "Failed checks:" >&2
for failed in "${FAILED[@]}"; do
  echo "- ${failed}" >&2
done
if [ "${#FAILED[@]}" -eq 1 ]; then
  exit "${LAST_CODE}"
fi
exit "${MULTIPLE_FAILED}"

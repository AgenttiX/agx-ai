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
Usage: $0 [-f|--fast] [-h|--help]

Run pyrefly check, pyrefly coverage check and ruff check in .venv with the vllm extra (vLLM and Triton for the code
of agx_ai/vllm), pyrefly check of agx_ai/openvino in .venv-openvino with the openvino extra (the two extras conflict),
and the documentation lint (pttools.docs.lint). On Windows, .venv has no vllm extra, as Triton has no wheels for it:
there, the uses of vLLM and Triton are checked only by the CI.

Options:
  -f, --fast  Skip the documentation lint, which is significantly slower than the other checks.
  -h, --help  Show this help.

Exit code: 0 if all checks pass, the exit code of the failed check if exactly one check fails,
and ${MULTIPLE_FAILED} if multiple checks fail.
EOF
}

# This project does not have Sphinx configured, so fast lint is always enabled.
FAST=true
# FAST=false
for arg in "$@"; do
  case "${arg}" in
    -f|--fast) FAST=true ;;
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

# The vllm extra provides vLLM and Triton for the code that runs in the vLLM images (agx_ai/vllm).
# "uv run" does not remove the packages of other extras, but "uv sync" without --extra vllm does.
VLLM_EXTRA=(--extra vllm)
if [ "${OS:-}" = Windows_NT ]; then
  echo "Windows: no vllm extra (Triton has no wheels), so the uses of vLLM and Triton are not type-checked here."
  VLLM_EXTRA=()
fi
run uv run "${VLLM_EXTRA[@]}" pyrefly check
run uv run "${VLLM_EXTRA[@]}" pyrefly coverage check
run uv run "${VLLM_EXTRA[@]}" ruff check
# The converters in agx_ai/openvino against OpenVINO and NNCF, in their own environment, as the openvino extra
# conflicts with the vllm extra (different PyTorch versions).
run env UV_PROJECT_ENVIRONMENT=.venv-openvino uv run --extra openvino pyrefly check agx_ai/openvino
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

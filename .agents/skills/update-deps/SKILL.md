---
name: update-deps
description: Update the uv dependencies of this repository - the lock file of the agx-ai package and that of the OpenVINO converter (openvino-npu-convert) - after verifying that the working tree is clean and that the latest commit has passed CI, and then fix the issues found by the lints, the unit tests and the Docker build of the converter, and commit the result. Use when asked to update, upgrade or bump the dependencies, the Python packages or uv.lock, or to fix Dependabot alerts of Python packages. Not for updating vLLM or its images (update-vllm) or the base images of the Dockerfiles.
---

# Update the uv dependencies

Follow these steps in order. When a step says **stop**, report the reason to the user and end the skill
without doing any of the later steps.

The repository has two uv projects, each with its own `uv.lock`:

| Directory | What it is for | Constraints in `pyproject.toml` |
|---|---|---|
| `.` | The `agx-ai` package: benchmarks, tools, lints and tests on the host | Lower bounds (`>=`). The extras `vllm` and `openvino` conflict, so the lock file has two versions of e.g. PyTorch. |
| `openvino-npu-convert` | The converter container for the Intel NPU | Exact versions (`==`), so `uv lock --upgrade` updates only the indirect dependencies |

The vLLM images are not built from these lock files.

## 1. Check for uncommitted changes

1. Run `git status --porcelain -- . ':!.claude'`.
   If it prints anything (modified, staged or untracked files), **stop** and list the uncommitted changes to the user.
   Do not stash or commit them: they may be the user's unfinished work or that of another session.
2. Run `git pull --rebase`.

## 2. Check that the latest commit has passed CI

The CI workflow is [`.github/workflows/main.yml`](../../../.github/workflows/main.yml) with the name `CI`.
It runs on every push: the build, the lint, the type checks with both extras, and the unit tests,
those of the converters with the versions of `openvino-npu-convert`.
The other workflows only build Docker images: their results do not matter here.

1. Find the CI run of the latest commit:
   `gh run list --workflow CI --commit "$(git rev-parse HEAD)" --json databaseId,status,conclusion,url,createdAt`
2. Act on the most recent run:
   - `completed` with the conclusion `success`: continue to step 3.
   - `completed` with any other conclusion: **stop**, and give the user the URL of the run and the names of the
     failed jobs (`gh run view <id> --json jobs --jq '.jobs[] | select(.conclusion != "success") | .name'`).
     If the user wants to continue anyway, do not count these failures as caused by the update.
   - `queued` or `in_progress`: wait for it with `gh run watch <id> --exit-status --interval 30` as a background
     command, and then act on its conclusion. Do not poll with short sleeps.
   - No run exists: the commit has most likely not been pushed (`git status -sb`).
     Ask the user for permission to run `git push` (use AskUserQuestion). List the commits (`git log origin/main..`)
     and the Docker images that the push would build (the workflows whose `paths` match the changed files).
     If the user declines, **stop**. If they agree, push, wait for the run to appear and to finish,
     and act on its conclusion. If no run appears within a few minutes, **stop** and tell the user.

The CI skips the tests that need a GPU, a CUDA toolkit or a running LLM server. The GPU tests are skipped on the host too,
as `uv.lock` has the CPU version of PyTorch: they run only in the vLLM images. List the skipped tests for step 5 with
`gh run view <id> --log | grep SKIPPED`.

## 3. Update the agx-ai package

1. Save the open Dependabot alerts of both lock files, for comparing in step 7:
   ```bash
   gh api --paginate 'repos/AgenttiX/agx-ai/dependabot/alerts?state=open&per_page=100' --jq '.[] | [.number, .security_advisory.severity, .dependency.manifest_path, .dependency.package.name, .security_vulnerability.first_patched_version.identifier // "no fix"] | @tsv'
   ```
   The alerts are not public. Do not write about unfixed ones in the repository (files, commit messages), only in the chat.
2. Run `uv lock --upgrade`, which prints the version changes. Save them for the report.
3. Run `uv tree --outdated --depth 1` to see which direct dependencies are still not at their latest version.
   To see what holds a package back, ask for the version without changing the lock file:
   `uv lock --upgrade-package 'numpy==X.Y.Z' --dry-run`. The usual reason is vLLM, which pins exact versions of
   e.g. PyTorch, compressed-tensors (so also the version of llm-compressor) and Numba (which limits NumPy).
4. Install the new versions into both environments:
   `uv sync --extra vllm && UV_PROJECT_ENVIRONMENT=.venv-openvino uv sync --extra openvino`

Do not loosen or remove version constraints or the `conflicts` in `pyproject.toml` to get newer versions.
Raising the lower bounds is not needed either, unless the code starts to need a newer version.
If a constraint prevents an upgrade that seems important (e.g. a security fix), tell the user instead.
If a new `vllm` is the reason for a change of its pins, update the comments on them in `pyproject.toml`
(the versions of PyTorch and llm-compressor). A new vLLM on PyPI affects only the lints here:
the images are updated with the `update-vllm` skill.

### Versions that follow the lock file

- **py-spy:** the Dockerfiles of the vLLM images install the version of `uv.lock`:
  `git grep -n 'py-spy==' -- '*Dockerfile*'` and `grep -A1 '^name = "py-spy"' uv.lock`.
  If they now differ, ask the user (use AskUserQuestion) whether to update the Dockerfiles too: pushing that change
  rebuilds the images of all computers. If the user declines, keep the old version in `uv.lock`
  (`uv lock --upgrade-package 'py-spy==<old>'`).
- **uv:** `uv --version` should satisfy the `uv_build` bounds in `[build-system]` of `pyproject.toml`.
  If it does not (a new minor version of uv), tell the user, and update the bounds if they agree.
  Check the change with `uv build --out-dir <scratchpad directory>`.

## 4. Update the OpenVINO converter

1. Run `uv lock --upgrade` in `openvino-npu-convert/`, which updates the indirect dependencies. Save the version changes.
   Run it with Python 3.14 (Ubuntu 26.04 has it as the system Python).
2. Run `uv tree --outdated --depth 1` there to see the new versions of the directly pinned packages.
3. Do not change the exact versions in `openvino-npu-convert/pyproject.toml` without asking (use AskUserQuestion,
   one question for all of them). Tell the user what the change means:
   - The converters store the versions of some of these packages (`git grep -n '"versions"' agx_ai/openvino`)
     with each converted model, and convert the model again when they change. This happens on the computer with the NPU
     (the L14), and the results can only be tested there.
   - `openvino` and `openvino-tokenizers` should match the OpenVINO version of the OVMS images
     (`git grep -n 'openvino/model_server@' -- '*docker-compose.yml'`, their version is in `openvino-l14/README.md`).
     If the matching version is not on PyPI, use the closest earlier one, as `openvino-npu-convert/README.md` explains.
     Do not update the OVMS images as a part of this skill.
   - NNCF supports only certain versions of OpenVINO and PyTorch: check its release notes.

   If the user agrees, change the versions, run `uv lock` again, and update the versions mentioned in
   `openvino-npu-convert/README.md`. If they decline, mention the alerts of step 3 that need these versions.

If neither lock file changed in steps 3 and 4, tell the user that the dependencies are already up to date and **stop**.

## 5. Run the checks

Run these at the same time, as they do not depend on each other (after the `uv sync` of step 3).
They take about a minute, but the Docker build can take longer when it has to download a new PyTorch,
so run them as a background command:

```bash
LOGS=...  # a directory in the scratchpad
(./lint.sh > "$LOGS/lint.log" 2>&1; echo "lint: exit code $?") &
(timeout 30m uv run pytest -rs > "$LOGS/pytest.log" 2>&1; echo "pytest: exit code $?") &
(uv run --locked --project openvino-npu-convert --isolated --with pytest pytest -o addopts= -rs tests/openvino > "$LOGS/converter.log" 2>&1; echo "converter tests: exit code $?") &
(docker build -f openvino-npu-convert/Dockerfile -t openvino-npu-convert:update-deps . > "$LOGS/docker.log" 2>&1; echo "docker: exit code $?") &
wait
```

1. **Lints and unit tests:** these passed in the CI before the update (step 2), so a new failure is usually caused by
   the update. The exception is a test that the CI skips but the host runs, e.g. with a local LLM server.
   Compare the skipped tests with those of the CI: no new test should be skipped because a package can no longer
   be imported. (`tests/vllm/patches/test_vllm_cpu_vision.py` was already skipped in 2026-12, as torchaudio needs the CUDA version
   of PyTorch.)
2. **The converter's tests** use its own lock file and convert tiny random models, so they find incompatible versions
   that an import does not (e.g. PyTorch 2.16 with OpenVINO 2026.5). None of them should be skipped.
   `convert_gemma4_qat` has no such test.
3. **The converter's image** (only if `openvino-npu-convert/uv.lock` changed). Check that the converters can be imported
   with the new versions, and then remove the image:
   ```bash
   for module in convert_int4_sym convert_gemma4_qat convert_embeddinggemma2; do
     docker run --rm --memory 8g openvino-npu-convert:update-deps python -m "agx_ai.openvino.$module" --help > /dev/null || echo "FAILED: $module"
   done
   docker image rm openvino-npu-convert:update-deps
   ```
   The real models and the NPU are not tested here. Say so in the report.
4. **The `embedding` extra** (only if sentence-transformers, torchvision, transformers or its PyTorch changed),
   which the lints and tests do not install:
   `uv run --isolated --extra embedding python -c "import sentence_transformers, torchvision"`

Do not pipe a check to `tail`, as that hides its exit code. Read the end of the log afterwards.

## 6. Fix the issues

- Prefer changing the code of this repository to work with the new versions.
  The code in `agx_ai/vllm/` runs in the vLLM images with **their** versions of the packages, not those of `uv.lock`:
  a fix there must work with both. Such a file is also in the `paths` of the image workflows, so pushing a change
  to it rebuilds images. List those workflows in the report
  (`git grep -n '<path>' -- .github/workflows`, and look for `**` patterns that cover the path).
- If a dependency has a bug, exclude its version in `pyproject.toml` (e.g. `"package >= X, != Y"`)
  with a comment that links to the upstream issue, run `uv lock` and `uv sync` again, and tell the user.
- Do not disable, skip or weaken tests or lint rules to make the checks pass, unless the user agrees.
- If a new version of pyrefly reports new errors, run the old version with the new packages
  (`uv run --extra vllm --with pyrefly==<old> pyrefly check`) to see whether they come from pyrefly itself
  or from the types of the other packages.
- If a type checker reveals a real bug whose fix changes the behavior of the code, report it to the user
  instead of fixing it silently.
- If you cannot fix a failure, keep the old version of the package that causes it
  (`uv lock --upgrade-package '<package>==<old>'`), and tell the user why.
  If that does not help either, **stop** and report what you tried, without committing.

If you changed anything in this step, run all the checks of step 5 again with the final version of the code.

## 7. Commit and report

Commit the changes to the current branch (which can be `main`) with the title `Update the uv dependencies`,
the most important version changes and the fixes in the message.
If the exact versions of the converter changed, commit them separately.
Do not push unless the user asks you to. Mention that pushing a change in `openvino-npu-convert/` builds its image.
If the user asks you to push, wait for the CI run of the commit as in step 2, and report its result.
If it fails although the local checks passed, fix the cause as in step 6.

In addition to the list that [`AGENTS.md`](../../../AGENTS.md) requires, report:

- the upgraded packages with their old and new versions, separately for each lock file
  (the direct dependencies and major versions first, the rest as a count or a short list),
- the direct dependencies that are not at their latest version, and what holds them back,
- which of the Dependabot alerts of step 3 the new versions fix, and which remain and why
  (GitHub closes the fixed ones after the push),
- the open pull requests of Dependabot for the uv projects that the update replaces
  (`gh pr list --author 'app/dependabot' --json number,title,url`). Dependabot closes them after the push.
  Do not close or merge them yourself,
- the issues found by each check and how they were fixed,
- the final results of the checks, and what was not tested (e.g. the conversions).

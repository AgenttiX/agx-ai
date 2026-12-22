# Which configurations an `optimize-*` skill is run for

The shared rules of the skills `optimize-llama-cpp`, `optimize-vllm`, `optimize-vllm-kernel-cpu`,
`optimize-vllm-kernel-cuda` and `optimize-vllm-kernel-vulkan`. Each skill says in its section "Scope" which
configurations it covers.

## 1. Find the configurations of this computer

Run `uv run agx-ai info`: the hardware, the repository hostname and the default configuration. Then list the
configurations that the skill covers and that can be run here:

- Compare the hardware with the "Hardware" sections of their READMEs. Most directories are named after the GPU or the
  computer, but not all (e.g. `vllm-inkling`).
- See also `DEFAULT_DIRS` and the lists of directories per computer in [`agx_ai/setups.py`](../agx_ai/setups.py), and
  `docker ps -a`.
- A directory can have several configurations: compose files, profiles and variants in `.env`, `config*.yaml`,
  `preset*.ini`.
- Directories that have a Dockerfile but nothing to start a server with (a compose file, a Podman unit `*.container` or
  a script), e.g. `vllm-mistral5`, only build images.

**Never run the skill for a configuration that cannot be run on this computer**, as every change has to be tested by
running it. Do not change such a configuration based on estimates or on results from other hardware either.

## 2. Resolve the argument

- **A directory** (e.g. `vllm-rtx3090-mistral5`, also as a path): the configurations in it, its default first.
- **The name of a configuration** (e.g. the variant `tp2-embedding`, or `config-qwen3.8-27b.yaml`): only that one.
- **The name of a model** (e.g. `Qwen4-35B-A3B`): the configurations of this computer that serve it, the model's default
  first. Compare with `model`, `served-model-name` and the sections of the presets, ignoring the case and the
  organization. If the name fits several models, ask the user which one is meant.
- **None:** all configurations from step 1, in the order of step 3.

If the argument fits only configurations of other computers, or ones that the skill does not cover, **stop**: tell the
user where they can be run or which skill covers them, and which configurations of this computer would be the closest.
Do not choose another one instead. If it fits some configurations of this computer and some of others, run the skill for
those of this computer and list the rest. If it fits nothing, create a new configuration only if the user asked for one,
and only for this computer.

## 3. Order

1. **The models from the most intelligent to the least.** The repository has no ranking, so compare recent independent
   results (e.g. the Artificial Analysis Intelligence Index) or else the benchmarks of the model cards, for the
   variants in use. The size of a model or its place as the default of the computer is not a measure of this.
   Embedding models and rerankers come after the LLMs.
2. **For each model, its default configuration first**: the computer's default configuration if it serves the model, or
   else the one that the READMEs recommend for it on this computer, or else what a plain `docker compose up -d` starts.
   Its other configurations follow before the next model.

Tell the user the list, the order and its reasons before the first benchmark, and continue without waiting for an
answer.

## 4. Several configurations of the same model

If an optimization of the default configuration also affects other configurations of the model on this computer (e.g.
through a shared image, patch or kernel, or a setting that they have too), decide at your discretion which of them to
test. Test at least those that could behave differently, e.g. with a nearly full VRAM, a much longer context, another
number of GPUs or parallel requests, or another KV cache type. List those that use the change without having been
tested. Then optimize in them only what is specific to them, instead of repeating the whole skill.

An optimization can also reach configurations of other computers through a shared image. They cannot be tested here, so
keep the change off by default for them, or list them as not tested.

## 5. Between the configurations

Finish one configuration (the skill's section "Finish", including the commit) before starting the next one, so that the
work can be interrupted at any point. Skip a configuration for which everything has been measured already and nothing
relevant has changed since. Run the benchmarks of only one configuration at a time.

In the final report, list the configurations that were optimized, those that were only tested, and those that were
skipped or not tested, with the reasons.

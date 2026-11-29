"""The code of the Qwen3.8-Flash-Next configuration (``vllm-rtx3090-flash-next``, see its README.md).

- Modules that the image copies into its vLLM (``vllm-rtx3090-flash-next/Dockerfile``), next to the runtime's own
  modules, so they import vLLM's modules and each other by vLLM's package paths.
- :mod:`.rvii_experts`: the Python part of the Radeon VII expert worker; its image copies the scripts into
  ``/opt/rvii`` with the rankings and usage data of ``vllm-rtx3090-flash-next/rvii_experts``.
- :mod:`.cpu_moe_bench` and :mod:`.kernel_bench`: offline benchmarks and analysis.
- :mod:`.isolate_cpus`: a host-side prototype.
"""

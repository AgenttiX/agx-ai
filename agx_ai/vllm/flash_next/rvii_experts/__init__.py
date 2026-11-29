"""The Python part of the Radeon VII expert worker (``vllm-rtx3090-flash-next/rvii_experts``, see its README.md).

The worker's image copies these scripts flat into ``/opt/rvii`` next to their data (rankings and usage), so they
import each other as top-level modules. From the repository, they find the data with :data:`DATA` of each script.
"""

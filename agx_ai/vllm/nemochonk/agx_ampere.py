"""The int8 stand-in for FP8 (E4M3) in the caches of Mistral 5 Nano, as Triton has no FP8 on Ampere.

The caches keep their layouts (one byte per value and FP32 scales per 128 values). The int8 scales are not rounded to
powers of two, as the kernels multiply with them in FP32.
"""

import torch
from vllm.platforms import current_platform

#: Whether the caches store int8 instead of FP8
INT8: bool = current_platform.is_cuda() and not current_platform.has_device_capability(89)
#: The dtype of the values of the key-value and the indexer's caches
CACHE_DTYPE: torch.dtype = torch.int8 if INT8 else torch.float8_e4m3fn

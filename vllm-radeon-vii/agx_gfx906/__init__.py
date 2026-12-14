# SPDX-License-Identifier: Apache-2.0
"""agx-ai: kernels for gfx906 (Radeon VII) in HIP, compiled in the image (../Dockerfile).

attn: attention over the int8 KV cache. gemv: linear layers for a few tokens. encoder_attn: bidirectional attention
of embedding models with GEMMs. rocblas_tuned: FP16 linear layers of many tokens with the fastest rocBLAS solution.
"""

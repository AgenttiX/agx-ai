"""The int8 and BF16 linear layers of Qwen4 on the CPU (with the ops of qwen4_ops.cpp).

PyTorch's BF16 matrix-vector products are slow on the Steam Frame's CPU (~5 GB/s): the 81 hyper-connections (2 x 4 MiB
of low-rank projections each) took 1.7 ms each per token, the lm_head (1 GiB) ~36 ms. convert_qwen4.py stores them in
int8 (groups of 32, as Q8_0), which matmul_i8 multiplies with SDOT (0.17 ms per hyper-connection). In int4 (KleidiAI),
they were faster but lost quality: 4 layers compared with transformers (README.md), the mean difference of the
log-probabilities grew from 0.078 to 0.196 with int4 hyper-connections and to 0.103 with an int4 lm_head; int8 0.080
and 0.086 (BF16 0.086).
"""

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

GROUP = 32


class Int8Linear(nn.Module):
    """y = x W^T with W in int8 and float32 scales in groups of 32, from convert_qwen4.py.

    The parameters are `weight_q` [N, K] and `weight_s` [N, K / 32].
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features: int = in_features
        self.out_features: int = out_features
        self.weight_q: nn.Parameter = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.int8),
                                                   requires_grad=False)
        self.weight_s: nn.Parameter = nn.Parameter(
            torch.empty(out_features, in_features // GROUP, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float32 [..., N]."""
        y = torch.ops.frame_qwen4.matmul_i8(x, self.weight_q, self.weight_s)
        return y.view(*x.shape[:-1], self.out_features)


class FrameUnquantizedLinearMethod(UnquantizedLinearMethod):
    """vLLM's unquantized (BF16) linear method with qwen4_ops.cpp's NEON GEMV for up to 8 rows (decoding).

    oneDNN took ~100 us for the router (256 x 2048), the GEMV 2-5 times less (gemv_bf16 uses PyTorch's linear for more
    rows). It keeps the BF16 weight (vLLM's CPU method replaces it with oneDNN's packed copy).
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        y = torch.ops.frame_qwen4.gemv_bf16(x, layer.weight)
        return y if bias is None else y + bias


def use_frame_bf16_linears(model: torch.nn.Module) -> None:
    """FrameUnquantizedLinearMethod for the model's unquantized linear layers."""
    for module in model.modules():
        # Not the Gated DeltaNet's conv1d (a "linear" layer with a 3-D weight that vLLM repacks for its convolution).
        if (isinstance(module, LinearBase) and type(module.quant_method) is UnquantizedLinearMethod
                and module.weight.ndim == 2):
            module.quant_method = FrameUnquantizedLinearMethod()

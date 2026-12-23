# TODO of the Muse Glimmer 1.5 configuration

1. A CUDA kernel for the int4 weights: a decode step takes 25.5 ms in the Triton GEMMs, and reading the weights at the
   memory's bandwidth would take ~15.5 ms. Prompts reach 2056 t/s in the GEMMs, a third of the int8 tensor cores' speed.
2. Test a prompt of the full 1M tokens.
3. More than one request at a time.

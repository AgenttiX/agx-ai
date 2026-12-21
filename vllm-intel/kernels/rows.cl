// Copies around the rows of a table that a host task reads (agx-ai, disk_embedding.py and ocl.cpp's gather_rows).

// The token ids into the memory that the host task reads (shared USM).
__kernel void copy_ids(const __global int* ids, __global int* out) {
  const int i = get_global_id(0);
  out[i] = ids[i];
}

// n 16-byte words of the rows (in shared USM) into the output tensor.
__kernel void copy_words(const __global uint4* src, __global uint4* dst, int n) {
  const int i = get_global_id(0);
  if (i < n) dst[i] = src[i];
}

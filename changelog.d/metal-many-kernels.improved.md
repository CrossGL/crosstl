- Metal files with hundreds of kernels translate faster: GLSL output copies only the helpers that a kernel uses, and the
  pass that keeps threadgroup barriers in step reads each helper once.

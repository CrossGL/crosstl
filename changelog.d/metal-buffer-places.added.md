- Pointers to a place inside one buffer of a Metal argument buffer, `device float* p = args.params[t] + offset;`, can be
  dereferenced, indexed and passed to functions in HLSL, GLSL and SPIR-V output, as PyTorch's optimizers do.

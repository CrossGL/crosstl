- WGSL output samples, fetches and gathers depth textures without a comparison, and Slang output accepts one that is
  used both with and without a comparison sampler.
- WGSL output declares a storage image that the shader never uses with `write` access. It had none, which WGSL
  rejects.
- Slang output writes `modf` and `frexp` whose second result has another type than Slang's own.

- `n * 2654435761` with a `uint n` wraps at 32 bits when it comes from HLSL or Mojo, as it does there. It was computed
  with 64 bits, which gave another result, and WGSL output refused it from Mojo.

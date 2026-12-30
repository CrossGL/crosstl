- A SPIR-V module without an entry point declares the `Linkage` capability and exports its functions, as SPIR-V
  requires. Such modules were invalid.
- HLSL and Slang output no longer print Metal's `[[visible]]` and `[[stitchable]]` as semantics.
- OpenGL output translates functions that sample through a `constexpr` sampler in a program without an entry point, and
  its header says which functions need that sampler state.

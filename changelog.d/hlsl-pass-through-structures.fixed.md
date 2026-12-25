A vertex shader that takes and returns one structure with a position, such as `V main(V input)` with `SV_Position`,
translates to SPIR-V, WGSL and Slang. An array of structures in a vertex input takes consecutive semantics on every
target, as in DXC. Both were refused.

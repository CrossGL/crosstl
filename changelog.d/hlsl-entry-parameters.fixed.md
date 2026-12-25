An `inout` parameter of a vertex or fragment entry point starts with the stage input in
GLSL, SPIR-V and Metal output, which read an undefined value. An `out` structure that
an HLSL entry point fills or copies as a whole translates. `out` coverage, stencil,
layer and viewport values keep their unsigned type in GLSL and SPIR-V output, and Metal
and WGSL output takes `out` parameters next to a returned structure.

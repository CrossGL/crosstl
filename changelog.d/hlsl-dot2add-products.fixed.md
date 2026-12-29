Keep the two products of HLSL `dot2add` in binary16 for native half vectors
when translating to Rust, SPIR-V, GLSL, GLSL ES and WGSL. Both additions
remain in binary32, matching DXC's SPIR-V output.

- `((device float*)&m[c])[r] = x` in Metal wrote column `c + 1` of the matrix. It writes row `r` of column `c`.
- A Metal kernel argument such as `constant float (&weights)[2][3]` that a function also takes was read 16 bytes apart in
  SPIR-V and GLSL, was not bound in Slang, and did not compile in HLSL and WGSL.
- A table of tables that is passed to a function did not compile in HLSL, and was refused in GLSL.
- GLSL output used an output structure without declaring it when a vertex function begins with `VertexOut out = {};` or
  copies the structure and all its members are built-in values.
- A parameter, variable or member of a Metal program with the name of a GLSL built-in, such as `gl_SubgroupSize`, was read
  as the built-in value.
- A Metal structure named like a CrossGL type, such as `RWStructuredBuffer`, takes another name.
- An atomic on an `int` view of a `uint` buffer whose result is not used was written as a declaration in HLSL.
- `intersection_query::reset` with `intersection_params()` passed the parameters as the instance mask.

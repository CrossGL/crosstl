- SPIR-V and Slang output take clip and cull distances as entry point parameters, also as vectors and as several
  semantic indices. SPIR-V refused them, and Slang wrote vectors that slangc rejects, in structures too.
- An `inout` parameter with `SV_Coverage` becomes the sample mask input and output in SPIR-V, Slang and GLSL output.

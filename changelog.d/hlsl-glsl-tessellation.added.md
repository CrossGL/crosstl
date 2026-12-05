HLSL output writes GLSL- and SPIR-V-form tessellation stages as hull and domain shaders. The control stage's
per-vertex arrays (`gl_in`, `gl_out` and user `in`/`out` arrays) become `InputPatch`/`OutputPatch` structs, its body
runs once per output control point, and a generated patch-constant function writes `SV_TessFactor`,
`SV_InsideTessFactor` and the `patch out` values. The evaluation stage reads `SV_DomainLocation` and the patch.
Domain, partitioning, winding and point mode come from the layout, the entry attributes or the program's other
stage. The patch-constant function replays the invocations, so a control stage that reads another invocation's
outputs, reads a per-patch value after a barrier, or writes memory or atomics outside the stage's interface is
refused instead of being run more than once.
An evaluation stage compiled without its control stage is refused when it reads `gl_PatchVerticesIn`, reads no
control point, or indexes one with a non-constant index, because the domain shader must repeat the hull's patch size.

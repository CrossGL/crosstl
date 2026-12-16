The GLSL importer now reads GLSL's two-argument `atan(y, x)` as CrossGL's
`atan(y, x)`, as the SPIR-V importer does. It wrote `atan2(y, x)`, the spelling
Metal's `atan2` imports to, so HLSL output reproduced Metal's `atan2` with a
polynomial helper instead of calling HLSL's `atan2`, and GLSL output wrapped the
source's `atan` in a bit-test helper.

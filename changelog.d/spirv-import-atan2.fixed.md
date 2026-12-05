The SPIR-V importer now reads GLSL.std.450 `Atan2` as CrossGL's two-argument
`atan(y, x)`. It wrote `atan2(y, x)`, the spelling Metal's `atan2` imports to,
so HLSL output reproduced Metal's `atan2` with a polynomial helper instead of
calling HLSL's `atan2`, and spirv->hlsl results differed from the source's
`Atan2` in the last bits.

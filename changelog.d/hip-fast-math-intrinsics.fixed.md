HIP input imports the fast single-precision intrinsics `__sinf`, `__cosf`,
`__tanf`, `__logf`, `__log2f`, `__powf`, `__exp10f`, `__fsqrt_rn` and
`__frsqrt_rn` as the CrossGL functions CUDA input writes for them. HIP input
kept them as calls, which Metal, HLSL, Slang and WGSL output wrote unchanged
and OpenGL output refused (#5372).

# CrossTL translation matrix: HLSL to GLSL ES

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native HLSL probe whose feature GLSL ES has too straight to GLSL ES, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 94.6 %: 382 supported, 22 refused, 0 wrong, 7 untested.

## Gaps

<details>
<summary>22 gaps: 22 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.opengl-lowering-unsupported: OpenGLLoweringRefused: OpenGL cannot lower N construct: GLSL ES image 'obj': GLSL ES declares every image with its format (ESSL N.N section N.N.N), and the source leaves the format to the bound image (target opengl) [project.translate.opengl-lowering-unsupported]` (12): `RWBuffer.GetDimensions`, `RWBuffer.Load`, `RWTexture1D.GetDimensions`, `RWTexture1D.Load`, `RWTexture1DArray.GetDimensions`, `RWTexture1DArray.Load`, `RWTexture2D.GetDimensions`, `RWTexture2D.Load`, `RWTexture2DArray.GetDimensions`, `RWTexture2DArray.Load`, `RWTexture3D.GetDimensions`, `RWTexture3D.Load`
- `project.translate.opengl-lowering-unsupported: OpenGLLoweringRefused: OpenGL cannot lower N construct: GLSL ES image 'img': GLSL ES declares every image with its format (ESSL N.N section N.N.N), and the source leaves the format to the bound image (target opengl) [project.translate.opengl-lowering-unsupported]` (8): `array-of-images`, `integer-storage-image`, `read-write-image`, `storage-image`, `storage-image-3d`, `storage-image-array`, `storage-texel-buffer`, `unorm-storage-image`
- `project.translate.opengl-lowering-unsupported: OpenGLLoweringRefused: OpenGL cannot lower N construct: GLSL version requirement: built-in variable 'gl_BaseVertex' does not exist in GLSL ES; the target is #version N es (target opengl) [project.translate.opengl-lowering-unsupported]`: `vertex-index`
- `project.translate.opengl-lowering-unsupported: OpenGLLoweringRefused: OpenGL cannot lower N constructs: GLSL version requirement: type 'dvec2' does not exist in GLSL ES; the target is #version N es; GLSL version requirement: type 'double' does not exist in GLSL ES; the target is #version N es (target opengl) [project.translate.opengl-lowering-unsupported]`: `fma`

</details>

<details>
<summary>7 untested: graphics 5, type 2</summary>

- `the target's own probe is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_EXT_clip_cull_distance` (2): `clip-distance`, `cull-distance`
- `the target's own probe is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`
- `the target's own probe is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_OES_viewport_array`: `viewport-index`

</details>

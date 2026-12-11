# CrossTL translation matrix: OpenCL C to GLSL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature GLSL has too straight to GLSL, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.2 %: 249 supported, 2 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>2 gaps: 2 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: read_imagef on tex: image1d_buffer_t has no CrossGL read (a depth image read returns one float, and a buffer image is not a texture) [project.translate.opencl-image-read-unsupported]`: `texel-buffer`
- `project.translate.opengl-private-pointer-unsupported: OpenGLPrivatePointerParameterError: OpenGL cannot prove the private pointer view offset for 'grow.a' into backing array 'values'`: `inout-argument-lvalues`

</details>

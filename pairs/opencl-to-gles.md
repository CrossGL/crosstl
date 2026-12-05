# CrossTL translation matrix: OpenCL C to GLSL ES

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature GLSL ES has too straight to GLSL ES, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 98.0 %: 240 supported, 5 refused, 0 wrong, 2 untested.

## Gaps

<details>
<summary>5 gaps: 5 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: read_imagef on tex: image1d_buffer_t has no CrossGL read (a depth image read returns one float, and a buffer image is not a texture) [project.translate.opencl-image-read-unsupported]`: `texel-buffer`
- `project.translate.opengl-fmod-unrepresentable: OpenGLFloatingRemainderError: OpenGL cannot preserve floating remainder for ('f32', 'float'): unsupported-profile`: `float-remainder`
- `project.translate.opengl-lowering-unsupported: OpenGLLoweringRefused: OpenGL cannot lower N construct: GLSL ES image 'img': GLSL ES declares every image with its format (ESSL N.N section N.N.N), and the source leaves the format to the bound image (target opengl) [project.translate.opengl-lowering-unsupported]`: `storage-texel-buffer`
- `project.translate.opengl-private-pointer-unsupported: OpenGLPrivatePointerParameterError: OpenGL cannot prove the private pointer view offset for 'grow.a' into backing array 'values'`: `inout-argument-lvalues`
- `project.translate.opengl-refused: OpenGLRefusal: GLSL ES storage image 'img' has format rgba32f and is both read and written or passed to a function; GLSL ES allows read-write access only to r32f, r32i and r32ui images`: `read-write-image`

</details>

<details>
<summary>2 untested: type 2</summary>

- `the target's own probe is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

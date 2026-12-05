# CrossTL translation matrix: OpenCL C to HIP

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature HIP has too straight to HIP, and hipcc checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 95.2 %: 240 supported, 9 refused, 3 wrong, 0 untested.

## Gaps

<details>
<summary>12 gaps: 9 refused, 3 wrong</summary>

Wrong, by cause:

- `dynamic initialization is not supported for __device__, __constant__, __shared__, and __managed__ variables.` (2): `constant-expression`, `constant-vector-array`
- `no matching function for call to 'nan'`: `nan`

Refused, by diagnostic:

- `project.translate.hip-fixed-sampler-state-unsupported: FixedSamplerStateUnsupportedError: fixed sampler state sampler(...) cannot be expressed for hip: hip has no shader-declared sampler state (target hip) [project.translate.hip-fixed-sampler-state-unsupported]` (7): `sampled-texture`, `texture-1d`, `texture-1d-array`, `texture-2d-array`, `texture-3d`, `texture-argument`, `texture-in-helper`
- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: read_imagef on tex: image1d_buffer_t has no CrossGL read (a depth image read returns one float, and a buffer image is not a texture) [project.translate.opencl-image-read-unsupported]`: `texel-buffer`
- `project.translate.opencl-record-semantics-unsupported: OpenCLRecordSemanticError: OpenCL union overlapping storage access from 'f' to 'u' is unsupported for record 'Bits' in object 'b'`: `union`

</details>

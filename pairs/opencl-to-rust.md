# CrossTL translation matrix: OpenCL C to Rust

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. The compute probes of its language constructs also ran on a runtime, compared with Rust's own. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.5 %: 245 supported, 1 refused, 8 wrong, 1 untested.

## Gaps

<details>
<summary>9 gaps: 1 refused, 8 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from rust-gpu, the translation computes different results from the native probe` (7): `sampled-texture`, `texture-1d`, `texture-1d-array`, `texture-2d-array`, `texture-3d`, `texture-argument`, `texture-in-helper`
- `the translation loses OpTypeSampler`: `shared-sampler`

Refused, by diagnostic:

- `project.translate.opencl-printf-value-unsupported: OpenCLPrintfValueUnsupportedError: OpenCL C printf returns an int (N, or -N on failure), and CrossGL printf, the Vulkan debug print, returns nothing, so its result cannot be read [project.translate.opencl-printf-value-unsupported]`: `printf`

</details>

<details>
<summary>1 untested: function 1</summary>

- `the target's own probe is rejected: error: Hypot not supported yet`: `hypot`

</details>

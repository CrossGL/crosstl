# CrossTL translation matrix: SPIR-V to CUDA

Measured on commit [`bc954c1`](https://github.com/CrossGL/crosstl/commit/bc954c1dab1dc4bd08b5195803376eed284e04fb) at 2026-12-19T07:20:08Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature CUDA has too straight to CUDA, and nvcc checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 258 supported, 0 refused, 0 wrong, 2 untested.

## Gaps

<details>
<summary>2 untested: type 2</summary>

- `slangc or spirv-dis is not installed` (2): `pointer-arithmetic`, `pointer-local`

</details>

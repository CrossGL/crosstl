# CrossTL translation matrix: WGSL to CUDA

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native WGSL probe whose feature CUDA has too straight to CUDA, and nvcc checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.4 %: 215 supported, 8 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>8 gaps: 8 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.array-constructor-unsupported: ArrayConstructorUnsupportedError: array constructor 'float[N]' is assigned to an array; the target builds arrays only in declarations and aggregate initializers, so the value cannot be built where the source builds it (target cuda) [project.translate.array-constructor-unsupported]` (3): `barrier-in-loop`, `shared-memory`, `shared-memory-in-helper`
- `project.translate.wgsl-import-unsupported: WgslImportError: WGSL input: <feature> is not supported (WGSL line N) (target cgl) [project.translate.wgsl-import-unsupported]` (2): `frexp`, `modf`
- `project.translate.array-constructor-unsupported: ArrayConstructorUnsupportedError: array constructor 'Pair[N]' is assigned to an array; the target builds arrays only in declarations and aggregate initializers, so the value cannot be built where the source builds it (target cuda) [project.translate.array-constructor-unsupported]`: `shared-struct-array`
- `project.translate.array-constructor-unsupported: ArrayConstructorUnsupportedError: array constructor 'float[N][N]' is assigned to an array; the target builds arrays only in declarations and aggregate initializers, so the value cannot be built where the source builds it (target cuda) [project.translate.array-constructor-unsupported]`: `shared-2d-array`
- `project.translate.array-constructor-unsupported: ArrayConstructorUnsupportedError: array constructor 'vec4[N]' is assigned to an array; the target builds arrays only in declarations and aggregate initializers, so the value cannot be built where the source builds it (target cuda) [project.translate.array-constructor-unsupported]`: `shared-vector-array`

</details>

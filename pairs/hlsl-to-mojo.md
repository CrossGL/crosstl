# CrossTL translation matrix: HLSL to Mojo

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native HLSL probe whose feature Mojo has too straight to Mojo, and mojo checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.1 %: 225 supported, 2 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>2 gaps: 2 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.mojo-refused: MojoRefusal: Mojo has no append or consume buffer: AppendStructuredBuffer obj needs a hidden element counter, and structured-buffer counters are not available in Mojo, whose kernels receive buffers as plain pointers`: `AppendStructuredBuffer.Append`
- `project.translate.mojo-refused: MojoRefusal: Unsupported Mojo buffer counter call buffer_increment_counter on RWStructuredBuffer obj; structured-buffer counters are not available in Mojo, whose kernels receive buffers as plain pointers`: `RWStructuredBuffer.IncrementCounter`

</details>

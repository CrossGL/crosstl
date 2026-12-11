# CrossTL translation matrix: Metal to WebGL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature WebGL has too straight to WebGL, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 15 supported, 0 refused, 0 wrong, 3 untested.

## Gaps

<details>
<summary>3 untested: function 3</summary>

- `metal is not installed to check the uniform-shaped metal probe` (3): `dfdx`, `dfdy`, `fwidth`

</details>

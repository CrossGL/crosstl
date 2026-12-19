# CrossTL translation matrix: Metal to WebGL

Measured on commit [`bc954c1`](https://github.com/CrossGL/crosstl/commit/bc954c1dab1dc4bd08b5195803376eed284e04fb) at 2026-12-19T07:20:08Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature WebGL has too straight to WebGL, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 15 supported, 0 refused, 0 wrong, 3 untested.

## Gaps

<details>
<summary>3 untested: function 3</summary>

- `metal is not installed to check the uniform-shaped metal probe` (3): `dfdx`, `dfdy`, `fwidth`

</details>

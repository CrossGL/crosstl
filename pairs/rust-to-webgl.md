# CrossTL translation matrix: Rust to WebGL

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature WebGL has too straight to WebGL, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 14 supported, 0 refused, 0 wrong, 4 untested.

## Gaps

<details>
<summary>4 untested: function 4</summary>

- `the rust probe reads and writes storage buffers, and GLSL ES 3.00 has no storage buffers: its storage qualifiers have no buffer (section 4.3); no uniform-shaped rust probe yet` (4): `Derivative::dfdx`, `Derivative::dfdy`, `Derivative::fwidth`, `SampledImage::sample`

</details>

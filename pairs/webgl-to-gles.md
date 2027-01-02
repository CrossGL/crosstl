# CrossTL translation matrix: WebGL to GLSL ES

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native WebGL probe whose feature GLSL ES has too straight to GLSL ES, and glslangValidator checked the result. The browser and target driver compared projected fragment colors (291 on webgl2-swiftshader-to-opengles-llvmpipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 299 supported, 0 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>3 supported compute probes a runtime did not run</summary>

- `on webgl2-swiftshader-to-opengles-llvmpipe, asin native comparison exceeded its bound against host arithmetic at component 0 (-1.2157654762268066 versus -1.2153751251046732)`: `asin`
- `on webgl2-swiftshader-to-opengles-llvmpipe, atan native comparison exceeded its bound against host arithmetic at component 1 (-0.18998761475086212 versus -0.18998828791871572)`: `atan`
- `on webgl2-swiftshader-to-opengles-llvmpipe, its native probe did not run (invalid)`: `struct-conditional`

</details>

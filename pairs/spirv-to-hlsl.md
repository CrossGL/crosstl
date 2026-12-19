# CrossTL translation matrix: SPIR-V to HLSL

Measured on commit [`bc954c1`](https://github.com/CrossGL/crosstl/commit/bc954c1dab1dc4bd08b5195803376eed284e04fb) at 2026-12-19T07:20:08Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature HLSL has too straight to HLSL, and dxc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.3 %: 435 supported, 0 refused, 3 wrong, 0 untested.

## Gaps

<details>
<summary>3 gaps: 0 refused, 3 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from dxc, the translation computes different results from the native probe` (3): `buffer-row-major-array`, `buffer-row-major-matrix`, `buffer-row-major-non-square`

</details>

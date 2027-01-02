# CrossTL translation matrix: GLSL ES to WGSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native GLSL ES probe whose feature WGSL has too straight to WGSL, and naga checked the result. The harness recorded compute probe verdicts (3 on opengles-llvmpipe-to-vulkan-lavapipe, 360 on vulkan-lavapipe, 1 on vulkan-lavapipe-to-webgpu-vulkan). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 366 supported, 0 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>1 supported compute probe a runtime did not run</summary>

- `on vulkan-lavapipe, the translation did not run (invalid)`: `specialization-array-size`

</details>

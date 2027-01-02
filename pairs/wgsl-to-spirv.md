# CrossTL translation matrix: WGSL to SPIR-V

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native WGSL probe whose feature SPIR-V has too straight to SPIR-V, and spirv-val checked the result. The harness recorded compute probe verdicts (370 on vulkan-lavapipe, 8 on webgpu-vulkan-to-vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 378 supported, 0 refused, 0 wrong, 0 untested.

No gaps.

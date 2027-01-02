# CrossTL translation matrix: OpenCL C to HLSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature HLSL has too straight to HLSL, and dxc checked the result. The compute probes of its language constructs also ran on a runtime (216 on vulkan-lavapipe), compared with HLSL's own probes. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 272 supported, 0 refused, 0 wrong, 0 untested.

No gaps.

# CrossTL translation matrix: Rust to OpenCL C

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature OpenCL C has too straight to OpenCL C, and clang checked the result. The harness recorded compute probe verdicts (127 on vulkan-lavapipe-to-opencl-pocl). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 306 supported, 0 refused, 0 wrong, 4 untested.

## Gaps

<details>
<summary>4 untested: function 4</summary>

- `untested in the rust input row: the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `untested in the rust input row: the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `untested in the rust input row: the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `untested in the rust input row: the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`

</details>

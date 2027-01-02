# CrossTL translation matrix: Rust to GLSL ES

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature GLSL ES has too straight to GLSL ES, and glslangValidator checked the result. The harness recorded compute probe verdicts (417 on vulkan-lavapipe, 22 on vulkan-lavapipe-to-opengles-llvmpipe; 3 linked in opengles-llvmpipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 448 supported, 0 refused, 0 wrong, 2 untested.

## Gaps

<details>
<summary>2 untested: type 2</summary>

- `the target's own probe is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

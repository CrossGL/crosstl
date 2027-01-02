# CrossTL translation matrix: SPIR-V to GLSL ES

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature GLSL ES has too straight to GLSL ES, and glslangValidator checked the result. The harness recorded compute probe verdicts (435 on vulkan-lavapipe, 26 on vulkan-lavapipe-to-opengles-llvmpipe; 3 linked in opengles-llvmpipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 470 supported, 0 refused, 0 wrong, 4 untested.

## Gaps

<details>
<summary>4 untested: graphics 2, type 2</summary>

- `the target's own probe is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

<details>
<summary>1 supported compute probe a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)`: `OpGroupNonUniformPartitionEXT`

</details>

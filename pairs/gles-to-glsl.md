# CrossTL translation matrix: GLSL ES to GLSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native GLSL ES probe whose feature GLSL has too straight to GLSL, and glslangValidator checked the result. The harness recorded compute probe verdicts (8 on opengles-llvmpipe-to-opengl-llvmpipe, 26 on opengles-llvmpipe-to-vulkan-lavapipe, 490 on vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 553 supported, 0 refused, 0 wrong, 4 untested.

## Gaps

<details>
<summary>4 untested: graphics 2, type 2</summary>

- `untested in the gles input row: the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `untested in the gles input row: the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `untested in the gles input row: the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

<details>
<summary>22 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (22): `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`

</details>

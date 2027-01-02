# CrossTL translation matrix: Rust to WGSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature WGSL has too straight to WGSL, and naga checked the result. The harness recorded compute probe verdicts (376 on vulkan-lavapipe, 1 on vulkan-lavapipe-to-webgpu-vulkan). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.0 %: 382 supported, 4 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>4 gaps: 4 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.wgsl-compare-level-unsupported: QuadComparisonUnsupportedError: 'textureCompareGrad' compares at a chosen level of detail, which WGSL's textureSampleCompare only does where the four pixels of a quad sample together: another stage than the fragment stage makes the call. Move the call to the top of a fragment shader, or use level N (target wgsl) [project.translate` (2): `Image::sample_depth_reference_by_gradient`, `Image::sample_depth_reference_with(grad)`
- `project.translate.wgsl-compare-level-unsupported: QuadComparisonUnsupportedError: 'textureCompareLod' compares at a chosen level of detail, which WGSL's textureSampleCompare only does where the four pixels of a quad sample together: another stage than the fragment stage makes the call. Move the call to the top of a fragment shader, or use level N (target wgsl) [project.translate.` (2): `Image::sample_depth_reference_by_lod`, `Image::sample_depth_reference_with(lod)`

</details>

<details>
<summary>1 supported compute probe a runtime did not run</summary>

- `on vulkan-lavapipe, the translation did not run (invalid)`: `workgroup_memory_barrier_with_group_sync`

</details>

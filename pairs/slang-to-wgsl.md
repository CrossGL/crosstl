# CrossTL translation matrix: Slang to WGSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Slang probe whose feature WGSL has too straight to WGSL, and naga checked the result. The harness recorded compute probe verdicts (380 on vulkan-lavapipe, 1 on vulkan-lavapipe-to-webgpu-vulkan). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.7 %: 385 supported, 1 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>1 gaps: 1 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.relative-vertex-id-unsupported: RelativeVertexIdUnsupportedError: gl_RelativeVertexID (Direct3D SV_VertexID): vertex entry point '<probe>' reads it, which excludes the draw's base vertex while the target's vertex index includes it, and WGSL has no base vertex built-in value to subtract; declare source_options={'zero_base_vertex': True} if every draw has a zero base v`: `vertex-index`

</details>

<details>
<summary>5 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (4): `unpackSnorm2x16ToHalf`, `unpackSnorm4x8ToHalf`, `unpackUnorm2x16ToHalf`, `unpackUnorm4x8ToHalf`
- `on vulkan-lavapipe, the translation did not run (invalid)`: `specialization-array-size`

</details>

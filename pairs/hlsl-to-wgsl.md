# CrossTL translation matrix: HLSL to WGSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native HLSL probe whose feature WGSL has too straight to WGSL, and naga checked the result. The harness recorded compute probe verdicts (418 on vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.9 %: 444 supported, 14 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>14 gaps: 14 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.wgsl-compare-level-unsupported: QuadComparisonUnsupportedError: 'textureCompareGrad' compares at a chosen level of detail, which WGSL's textureSampleCompare only does where the four pixels of a quad sample together: another stage than the fragment stage makes the call. Move the call to the top of a fragment shader, or use level N (target wgsl) [project.translate` (6): `Texture1D.SampleCmpGrad`, `Texture1DArray.SampleCmpGrad`, `Texture2D.SampleCmpGrad`, `Texture2DArray.SampleCmpGrad`, `TextureCUBE.SampleCmpGrad`, `TextureCUBEArray.SampleCmpGrad`
- `project.translate.wgsl-compare-level-unsupported: QuadComparisonUnsupportedError: 'textureCompareLod' compares at a chosen level of detail, which WGSL's textureSampleCompare only does where the four pixels of a quad sample together: another stage than the fragment stage makes the call. Move the call to the top of a fragment shader, or use level N (target wgsl) [project.translate.` (6): `Texture1D.SampleCmpLevel`, `Texture1DArray.SampleCmpLevel`, `Texture2D.SampleCmpLevel`, `Texture2DArray.SampleCmpLevel`, `TextureCUBE.SampleCmpLevel`, `TextureCUBEArray.SampleCmpLevel`
- `project.translate.relative-vertex-id-unsupported: RelativeVertexIdUnsupportedError: gl_RelativeVertexID (Direct3D SV_VertexID): vertex entry point '<probe>' reads it, which excludes the draw's base vertex while the target's vertex index includes it, and WGSL has no base vertex built-in value to subtract; declare source_options={'zero_base_vertex': True} if every draw has a zero base v`: `vertex-index`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support CrossGL resource type sampler2DMSArray yet; split texture/sampler/storage bindings are required`: `Texture2DArrayMS.Load`

</details>

# CrossTL translation matrix: HLSL to WGSL

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native HLSL probe whose feature WGSL has too straight to WGSL, and naga checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 93.9 %: 432 supported, 23 refused, 5 wrong, 1 untested.

## Gaps

<details>
<summary>28 gaps: 23 refused, 5 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from dxc and naga, the translation computes different results from the native probe` (5): `Texture1D.SampleCmpLevelZero`, `Texture1DArray.Load`, `Texture1DArray.SampleCmpLevelZero`, `Texture1DArray.SampleGrad`, `Texture1DArray.SampleLevel`

Refused, by diagnostic:

- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support CrossGL texture function textureCompareGrad yet` (6): `Texture1D.SampleCmpGrad`, `Texture1DArray.SampleCmpGrad`, `Texture2D.SampleCmpGrad`, `Texture2DArray.SampleCmpGrad`, `TextureCUBE.SampleCmpGrad`, `TextureCUBEArray.SampleCmpGrad`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target only lowers textureCompareLod() when the explicit LOD operand is literal N because textureSampleCompareLevel samples mip level N` (6): `Texture1D.SampleCmpLevel`, `Texture1DArray.SampleCmpLevel`, `Texture2D.SampleCmpLevel`, `Texture2DArray.SampleCmpLevel`, `TextureCUBE.SampleCmpLevel`, `TextureCUBEArray.SampleCmpLevel`
- `project.translate.wgsl-texture-operand-unsupported: TextureOperandUnsupportedError: 'textureCompare' is a depth comparison with a level-of-detail bias, which wgsl output cannot carry: WGSL's textureSampleCompare takes no bias (WGSL section N.N) (target wgsl) [project.translate.wgsl-texture-operand-unsupported]` (6): `Texture1D.SampleCmpBias`, `Texture1DArray.SampleCmpBias`, `Texture2D.SampleCmpBias`, `Texture2DArray.SampleCmpBias`, `TextureCUBE.SampleCmpBias`, `TextureCUBEArray.SampleCmpBias`
- `project.translate.relative-vertex-id-unsupported: RelativeVertexIdUnsupportedError: gl_RelativeVertexID (Direct3D SV_VertexID): vertex entry point '<probe>' reads it, which excludes the draw's base vertex while the target's vertex index includes it, and WGSL has no base vertex built-in value to subtract; declare source_options={'zero_base_vertex': True} if every draw has a zero base v`: `vertex-index`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support CrossGL resource type sampler2DMSArray yet; split texture/sampler/storage bindings are required`: `Texture2DArrayMS.Load`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support CrossGL resource type samplerBuffer yet; split texture/sampler/storage bindings are required`: `Buffer.Load`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target requires storage image resource img to name its texel format: @texel(unorm, vec4) leaves the channel width to the bound view, and a WGSL storage texture declares one texel format (WGSL section N.N.N)`: `unorm-storage-image`
- `project.translate.wgsl-texture-bias-unsupported: WGSLTextureBiasUnsupportedError: WGSL target cannot lower texture() with a bias on obj: textureSampleBias has no overload for texture_1d<f32>; it takes 2D, 2D array, 3D, cube and cube array textures (target wgsl) [project.translate.wgsl-texture-bias-unsupported]`: `Texture1D.SampleBias`

</details>

<details>
<summary>1 untested: function 1</summary>

- `the target's own probe is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `WaveIsFirstLane`

</details>

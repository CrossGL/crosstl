# CrossTL translation matrix: Metal to SPIR-V

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature SPIR-V has too straight to SPIR-V, and spirv-val checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.6 %: 430 supported, 11 refused, 4 wrong, 0 untested.

## Gaps

<details>
<summary>15 gaps: 11 refused, 4 wrong</summary>

Wrong, by cause:

- `the translation loses ExecutionMode.PixelInterlockOrderedEXT, Capability.FragmentShaderPixelInterlockEXT, OpBeginInvocationInterlockEXT` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the translation calls no NMax and tests no operand for NaN`: `max3`
- `the translation calls no NMin and tests no operand for NaN`: `min3`

Refused, by diagnostic:

- `project.translate.vulkan-builtin-unsupported: SPIRVBuiltinLoweringError: Cannot lower call to 'atomicCompareExchangeWeak' to SPIR-V: it is neither a declared function nor a built-in with a SPIR-V lowering` (2): `atomic_compare_exchange_weak`, `atomic_compare_exchange_weak_explicit`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: atomicMax currently supports only int or uint buffer members (target vulkan) [project.translate.vulkan-lowering-unsupported]` (2): `atomic_max`, `atomic_max_explicit`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: atomicMin currently supports only int or uint buffer members (target vulkan) [project.translate.vulkan-lowering-unsupported]` (2): `atomic_min`, `atomic_min_explicit`
- `project.translate.unsupported-feature: UnsupportedSPIRVFeatureError: SPIR-V requires a concrete fixed-array extent for local variable t; could not resolve 'N'`: `constant-array-size`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: Constructor mat2 expected N components but got N (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `buffer-row-major-matrix`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: Constructor mat3x2 expected N components but got N (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `buffer-row-major-non-square`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: Constructor mat2 expected N components but got N; Constructor mat2 expected N components but got N (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `buffer-row-major-array`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: Could not find member tex in Slot_std430_9; Failed to evaluate argument for textureLod; textureLod requires a sampled image operand (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `unsized-array-of-textures`

</details>

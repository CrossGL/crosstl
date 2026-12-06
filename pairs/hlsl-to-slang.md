# CrossTL translation matrix: HLSL to Slang

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native HLSL probe whose feature Slang has too straight to Slang, and slangc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 98.3 %: 516 supported, 6 refused, 3 wrong, 0 untested.

## Gaps

<details>
<summary>9 gaps: 6 refused, 3 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from dxc and slangc, the translation is rejected by the runtime` (2): `QuadAll`, `QuadAny`
- `on vulkan-lavapipe as SPIR-V from dxc and slangc, the translation computes different results from the native probe`: `cross`

Refused, by diagnostic:

- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang structured buffer: atomicExchange requires scalar int or uint RWStructuredBuffer element (target slang) [project.translate.slang-lowering-unsupported]`: `InterlockedExchange`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang wave intrinsic: WaveActiveAllEqual returns bool but target expects bool2 (target slang) [project.translate.slang-lowering-unsupported]`: `WaveActiveAllEqual`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: call to interpolateAtOffset: interpolateAtOffset is a built-in function of another language, and Slang declares no function of that name (target slang) [project.translate.slang-lowering-unsupported]`: `EvaluateAttributeSnapped`
- `project.translate.slang-refused: SlangRefusal: Slang geometry stage must declare at most one stream output parameter`: `geometry-streams`
- `project.translate.slang-shader-execution-reordering-unsupported: ShaderExecutionReorderingUnsupportedError: dx::MaybeReorderThread (HLSL Shader Model N.N shader execution reordering) cannot be carried to slang: the Slang generator does not lower it to Slang's ReorderThread (target slang) [project.translate.slang-shader-execution-reordering-unsupported]`: `dx::MaybeReorderThread`
- `project.translate.slang-texture-residency-unsupported: TextureResidencyUnsupportedError: texture operation 'textureResident' reports tile residency, which slang cannot carry here: the slang emitter has no lowering for texture residency feedback (target slang) [project.translate.slang-texture-residency-unsupported]`: `CheckAccessFullyMapped`

</details>

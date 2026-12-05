# CrossTL translation matrix: WGSL to Slang

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native WGSL probe whose feature Slang has too straight to Slang, and slangc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 97.0 %: 356 supported, 4 refused, 7 wrong, 1 untested.

## Gaps

<details>
<summary>11 gaps: 4 refused, 7 wrong</summary>

Wrong, by cause:

- `error[E30011]: left of '=' is not an l-value` (2): `global-array`, `global-variable`
- `error[E30019]: type mismatch in expression: expected an expression of type 'float[N]', got 'float[N]'` (2): `array-of-arrays`, `shared-2d-array`
- `on vulkan-lavapipe as SPIR-V from naga and slangc, the translation binds other resources than the native probe`: `specialization-workgroup-size`
- `on vulkan-lavapipe as SPIR-V from naga and slangc, the translation computes different results from the native probe`: `determinant`
- `the translation loses Decoration.DescriptorSet`: `descriptor-set`

Refused, by diagnostic:

- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang has no system value for the built-in @<feature>; it would become a user varying, not the built-in (target slang) [project.translate.slang-lowering-unsupported]` (4): `num-subgroups`, `num-subgroups-in-helper`, `subgroup-id`, `subgroup-id-in-helper`

</details>

<details>
<summary>1 untested: function 1</summary>

- `untested in the wgsl input row: the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

</details>

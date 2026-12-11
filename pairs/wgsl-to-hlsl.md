# CrossTL translation matrix: WGSL to HLSL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native WGSL probe whose feature HLSL has too straight to HLSL, and dxc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 98.6 %: 349 supported, 2 refused, 3 wrong, 1 untested.

## Gaps

<details>
<summary>5 gaps: 2 refused, 3 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from naga and dxc, the translation computes different results from the native probe` (2): `determinant`, `uniform-std140-vector`
- `the translation loses Decoration.DescriptorSet`: `descriptor-set`

Refused, by diagnostic:

- `project.translate.wgsl-import-unsupported: WgslImportError: WGSL input: <feature> is not supported (WGSL line N) (target cgl) [project.translate.wgsl-import-unsupported]` (2): `frexp`, `modf`

</details>

<details>
<summary>1 untested: function 1</summary>

- `untested in the wgsl input row: the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

</details>

# CrossTL translation matrix: SPIR-V to HLSL

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature HLSL has too straight to HLSL, and dxc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 95.7 %: 419 supported, 13 refused, 6 wrong, 0 untested.

## Gaps

<details>
<summary>19 gaps: 13 refused, 6 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from dxc, the translation computes different results from the native probe` (4): `Atan2`, `buffer-row-major-array`, `buffer-row-major-matrix`, `buffer-row-major-non-square`
- `validation errors` (2): `layer`, `viewport-index`

Refused, by diagnostic:

- `project.translate.directx-stage-attributes-missing: DirectXStageAttributesMissingError: DirectX tessellation_evaluation stage requires HLSL attribute(s): domain; HLSL fixes them on the entry point, which carries them as @-attributes, and a GLSL or SPIR-V tessellation stage holds only part of them (target directx) [project.translate.directx-stage-attributes-missing]` (5): `tessellation-domain-isolines`, `tessellation-domain-quads`, `tessellation-evaluation`, `tessellation-level-input`, `tessellation-patch-input`
- `project.translate.directx-refused: DirectXRefusal: DirectX tessellation_control stage cannot call barrier; 'barrier' lowers to GroupMemoryBarrierWithGroupSync, which is only valid in compute, mesh, or amplification/task stages` (4): `tessellation-control-point-mode`, `tessellation-control-spacing-fractional-even`, `tessellation-control-spacing-fractional-odd`, `tessellation-control-winding-ccw`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N constructs: function: call to 'beginInvocationInterlockARB', a built-in function of another shading language that DirectX does not define and the program does not declare; function: call to 'endInvocationInterlockARB', a built-in function of another shading language that Direc` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `project.translate.directx-stage-attributes-missing: DirectXStageAttributesMissingError: DirectX tessellation_control stage requires HLSL attribute(s): domain, outputcontrolpoints, outputtopology, partitioning, patchconstantfunc; HLSL fixes them on the entry point, which carries them as @-attributes, and a GLSL or SPIR-V tessellation stage holds only part of them (target directx) [proje` (2): `tessellation-control`, `tessellation-patch-output`

</details>

# CrossTL translation matrix: SPIR-V to Slang

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature Slang has too straight to Slang, and slangc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 93.3 %: 449 supported, 18 refused, 14 wrong, 0 untested.

## Gaps

<details>
<summary>32 gaps: 18 refused, 14 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from slangc, the translation binds other resources than the native probe` (9): `num-subgroups`, `num-subgroups-in-helper`, `specialization-workgroup-size`, `subgroup-id`, `subgroup-id-in-helper`, `subgroup-invocation-id`, `subgroup-invocation-id-in-helper`, `subgroup-size`, `subgroup-size-in-helper`
- `on vulkan-lavapipe as SPIR-V from slangc, the translation computes different results from the native probe` (3): `buffer-row-major-array`, `buffer-row-major-matrix`, `buffer-row-major-non-square`
- `on vulkan-lavapipe as SPIR-V from slangc, the translation is rejected by the runtime` (2): `OpGroupNonUniformQuadAllKHR`, `OpGroupNonUniformQuadAnyKHR`

Refused, by diagnostic:

- `project.translate.slang-refused: SlangRefusal: Slang tessellation factor built-ins <feature> and <feature> require an explicit patch constant function return value using SV_TessFactor and SV_InsideTessFactor` (7): `tessellation-control`, `tessellation-control-point-mode`, `tessellation-control-spacing-fractional-even`, `tessellation-control-spacing-fractional-odd`, `tessellation-control-winding-ccw`, `tessellation-level-input`, `tessellation-patch-output`
- `project.translate.slang-refused: SlangRefusal: Slang tessellation_evaluation stage requires a domain attribute` (4): `tessellation-domain-isolines`, `tessellation-domain-quads`, `tessellation-evaluation`, `tessellation-patch-input`
- `project.translate.slang-refused: SlangRefusal: Unsupported <feature> stage parameter semantic for Slang codegen; expected uint type` (4): `base-instance`, `layer`, `sample-mask-input`, `viewport-index`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: call to beginInvocationInterlockARB: beginInvocationInterlockARB is a built-in function of another language, and Slang declares no function of that name; call to endInvocationInterlockARB: endInvocationInterlockARB is a built-in function of another language, and Slan` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `project.translate.slang-refused: SlangRefusal: Slang geometry stage must declare at most one stream output parameter`: `geometry-streams`

</details>

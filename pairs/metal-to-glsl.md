# CrossTL translation matrix: Metal to GLSL

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature GLSL has too straight to GLSL, and glslangValidator checked the result. The compute probes of its language constructs also ran on a runtime, compared with GLSL's own. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.8 %: 438 supported, 0 refused, 1 wrong, 3 untested.

## Gaps

<details>
<summary>1 gaps: 0 refused, 1 wrong</summary>

Wrong, by cause:

- `the translation loses Capability.RuntimeDescriptorArray`: `unsized-array-of-textures`

</details>

<details>
<summary>3 untested: graphics 2, stage 1</summary>

- `Metal sets a patch's partitioning and winding on the render pipeline (MTLRenderPipelineDescriptor's tessellationPartitionMode and tessellationOutputWindingOrder, pow2 and clockwise by default), while GLSL states the spacing and the vertex order only in the evaluation shader's input layout, as equal, fractional even or fractional odd spacing, with no pow2 spacing (GLSL 4.60 and GLSL ES 3.20, secti…` (3): `tessellation-domain-quads`, `tessellation-evaluation`, `tessellation-patch-input`

</details>

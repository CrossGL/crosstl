# CrossTL translation matrix: Metal to GLSL ES

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature GLSL ES has too straight to GLSL ES, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.0 %: 408 supported, 4 refused, 0 wrong, 7 untested.

## Gaps

<details>
<summary>4 gaps: 4 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.gles-wide-integer-unsupported: WideIntegerUnsupportedError: gles output cannot write the N-bit atomic 'atomicMax': GLSL ES N.N has no N-bit integer type (section N.N) (target gles) [project.translate.gles-wide-integer-unsupported]` (2): `atomic_max`, `atomic_max_explicit`
- `project.translate.gles-wide-integer-unsupported: WideIntegerUnsupportedError: gles output cannot write the N-bit atomic 'atomicMin': GLSL ES N.N has no N-bit integer type (section N.N) (target gles) [project.translate.gles-wide-integer-unsupported]` (2): `atomic_min`, `atomic_min_explicit`

</details>

<details>
<summary>7 untested: graphics 4, stage 1, type 2</summary>

- `Metal sets a patch's partitioning and winding on the render pipeline (MTLRenderPipelineDescriptor's tessellationPartitionMode and tessellationOutputWindingOrder, pow2 and clockwise by default), while GLSL states the spacing and the vertex order only in the evaluation shader's input layout, as equal, fractional even or fractional odd spacing, with no pow2 spacing (GLSL 4.60 and GLSL ES 3.20, secti…` (3): `tessellation-domain-quads`, `tessellation-evaluation`, `tessellation-patch-input`
- `the target's own probe is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the target's own probe is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

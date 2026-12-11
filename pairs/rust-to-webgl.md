# CrossTL translation matrix: Rust to WebGL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature WebGL has too straight to WebGL, and glslangValidator checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 71.4 %: 10 supported, 3 refused, 1 wrong, 4 untested.

## Gaps

<details>
<summary>4 gaps: 3 refused, 1 wrong</summary>

Wrong, by cause:

- `the translation loses BuiltIn.InstanceIndex`: `instance-index`

Refused, by diagnostic:

- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_FragDepth on parameter 'depth' of '<probe>' is not a fragment input in GLSL; GLSL declares gl_FragDepth as an output of fragment (GLSL N.N section N.N) (target webgl) [project.translate.builtin-value-unsupported]`: `fragment-depth`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_PointSize on parameter 'size' of '<probe>' is not a vertex input in GLSL; GLSL declares gl_PointSize as an input of fragment, geometry, tessellation_control, tessellation_evaluation and an output of geometry, mesh, tessellation_control, tessellation_evaluation, vertex (GLSL N.N section N.N) (targe`: `point-size`
- `project.translate.webgl-lowering-unsupported: WebGLLoweringRefused: WebGL cannot lower N construct: call to 'discard', which is neither a GLSL built-in function nor a function the program declares (target webgl) [project.translate.webgl-lowering-unsupported]`: `discard`

</details>

<details>
<summary>4 untested: function 4</summary>

- `the rust probe reads and writes storage buffers, and GLSL ES 3.00 has no storage buffers: its storage qualifiers have no buffer (section 4.3); no uniform-shaped rust probe yet` (4): `Derivative::dfdx`, `Derivative::dfdy`, `Derivative::fwidth`, `SampledImage::sample`

</details>

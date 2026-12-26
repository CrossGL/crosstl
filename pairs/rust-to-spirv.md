# CrossTL translation matrix: Rust to SPIR-V

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature SPIR-V has too straight to SPIR-V, and spirv-val checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 98.6 %: 481 supported, 6 refused, 1 wrong, 0 untested.

## Gaps

<details>
<summary>7 gaps: 6 refused, 1 wrong</summary>

Wrong, by cause:

- `line N: OpLoad Result Type <id> 'N[%_arr_uint_int_1]' does not match Pointer <id> 'N[%gl_SampleMaskIn]'s type.`: `sample-mask-input`

Refused, by diagnostic:

- `project.translate.vulkan-geometry-stream-unsupported: GeometryStreamUnsupportedError: geometry entry point parameter '<probe>' (no system value) is neither the input primitive, the output stream, SV_GSInstanceID nor SV_PrimitiveID; vulkan geometry shaders write vertices through stage outputs and EmitVertex() (target vulkan) [project.translate.vulkan-geometry-stream-unsupported]` (3): `emit_stream_vertex`, `end_primitive`, `end_stream_primitive`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: inline assembly 'asm!' is written for one instruction set, and CrossGL has no inline assembly (target cgl) [project.translate.rust-import-unsupported]` (2): `texel-buffer`, `texture-1d-array`
- `project.translate.vulkan-geometry-stream-unsupported: GeometryStreamUnsupportedError: geometry entry point parameter '<probe>' (no system value) is neither the input primitive, the output stream, SV_GSInstanceID nor SV_PrimitiveID; vulkan geometry shaders write vertices through stage outputs and EmitVertex() (target vulkan) [project.translate.vulkan-geometry-stream-unsupported]`: `emit_vertex`

</details>

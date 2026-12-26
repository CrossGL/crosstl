# CrossTL translation matrix: Rust to HLSL

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature HLSL has too straight to HLSL, and dxc checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 98.2 %: 499 supported, 7 refused, 2 wrong, 0 untested.

## Gaps

<details>
<summary>9 gaps: 7 refused, 2 wrong</summary>

Wrong, by cause:

- `validation errors`: `stencil-export`
- `no member named 'sample_depth_reference_with' in 'Texture2D<vector<float, 4> >'`: `Image::sample_depth_reference_with(bias)`

Refused, by diagnostic:

- `project.translate.directx-refused: DirectXRefusal: DirectX geometry stage parameters must include an HLSL stream output parameter: PointStream<T>, LineStream<T>, or TriangleStream<T>` (2): `emit_vertex`, `end_primitive`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: inline assembly 'asm!' is written for one instruction set, and CrossGL has no inline assembly (target cgl) [project.translate.rust-import-unsupported]` (2): `texel-buffer`, `texture-1d-array`
- `project.translate.directx-refused: DirectXRefusal: DirectX fragment stage SV_Coverage parameter 'mask' must be scalar uint, or the one-word int, int[N] or uint[N] coverage input`: `sample-mask`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: the macro 'spirv_std::debug_printf!' has no CrossGL translation: its expansion is not known to the importer (target cgl) [project.translate.rust-import-unsupported]`: `debug_printf!`
- `project.translate.unresolved-source-type: DirectXUnresolvedSourceTypeError: DirectX translation could not resolve source type metadata for storage image resource argument 'img' used by operation 'imageStore' in function '<probe>'. Declare or annotate the source resource type before translating to DirectX.`: `storage-texel-buffer`

</details>

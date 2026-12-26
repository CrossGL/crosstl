# CrossTL translation matrix: Slang to Rust

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Slang probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 97.7 %: 458 supported, 9 refused, 2 wrong, 0 untested.

## Gaps

<details>
<summary>11 gaps: 9 refused, 2 wrong</summary>

Wrong, by cause:

- `Before SPIR-V N.N, Index must be a constant instruction`: `QuadReadLaneAt`
- `error[E0405]: cannot find trait 'IArithmetic' in this scope`: `generic-function`

Refused, by diagnostic:

- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'ReportHitOptix' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]`: `ReportHitOptix`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in SV_PointCoord is not a rust-gpu fragment input (target rust) [project.translate.rust-lowering-unsupported]`: `point-coordinate`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: type imageBuffer<...>: built-in type template with no Rust spelling (target rust) [project.translate.rust-lowering-unsupported]`: `storage-texel-buffer`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: ray tracing: ray_closest_hit entry point '<probe>': 'CallShader' hands on 'payload', which is the incoming_ray_payload variable; ray tracing: 'CallShader' takes the shader index as a constant generic parameter of execute_callable, which needs an integer literal (target r`: `CallShader`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang InterlockedAddF16x2 has no CrossGL atomic operation (target cgl) [project.translate.slang-import-unsupported]`: `InterlockedAddF16x2`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang InterlockedCompareStoreFloatBitwise needs a float location (target cgl) [project.translate.slang-import-unsupported]`: `InterlockedCompareStoreFloatBitwise`
- `project.translate.structured-layout-unsupported: StructuredLayoutUnsupportedError: buffer_dimensions with a stride output: the buffer outp declares no buffer layout, and the rust buffer rules are not modelled (target rust) [project.translate.structured-layout-unsupported]`: `runtime-array-length`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'concat' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target rust) [project.translate.undeclared-function]`: `concat`
- `project.translate.workgroup-uniform-load-unsupported: WorkgroupUniformLoadError: workgroupUniformLoad: '<probe>' is not a shared variable declared at program or stage scope for rust (target rust) [project.translate.workgroup-uniform-load-unsupported]`: `workgroupUniformLoad`

</details>

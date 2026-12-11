# CrossTL translation matrix: WGSL to Rust

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native WGSL probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.3 %: 339 supported, 8 refused, 5 wrong, 1 untested.

## Gaps

<details>
<summary>13 gaps: 8 refused, 5 wrong</summary>

Wrong, by cause:

- `error[E0384]: cannot assign to immutable argument '<probe>'` (5): `barrier-in-loop`, `shared-memory`, `shared-memory-in-helper`, `shared-struct-array`, `shared-vector-array`

Refused, by diagnostic:

- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'float[N][N]' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]` (2): `array-of-arrays`, `shared-2d-array`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'atomicSub' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]`: `atomicSub`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: uniform 'params': 'Params.b' is at std140 offset N, rust-gpu lays it out at offset N (target rust) [project.translate.rust-lowering-unsupported]`: `uniform-std140-vector`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: uniform 'params': 'Params.m column N' is at std140 offset N, rust-gpu lays it out at offset N (target rust) [project.translate.rust-lowering-unsupported]`: `uniform-matrix3`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in gl_SampleMaskIn is not a rust-gpu fragment input (target rust) [project.translate.rust-lowering-unsupported]`: `sample-mask-input`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in gl_SampleMask is not a rust-gpu fragment output (target rust) [project.translate.rust-lowering-unsupported]`: `sample-mask`
- `project.translate.rust-refused: RustRefusal: type: glam has no 2x3 matrix of f32 (Mat2x3<f32>); rust-gpu shaders have square f32 and f64 matrices`: `matrix-resize`

</details>

<details>
<summary>1 untested: function 1</summary>

- `untested in the wgsl input row: the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

</details>

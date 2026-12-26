# CrossTL translation matrix: Metal to Rust

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. The compute probes of its language constructs also ran on a runtime, compared with Rust's own. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.3 %: 408 supported, 3 refused, 0 wrong, 2 untested.

## Gaps

<details>
<summary>3 gaps: 3 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'NonUniformResourceIndex' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]` (2): `array-of-textures-loop-index`, `unsized-array-of-textures`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: type: Vec<f32> is a heap vector, which a no_std rust-gpu shader cannot allocate; type: a dynamic array (Vec) needs an allocator, which rust-gpu shaders do not have (target rust) [project.translate.rust-lowering-unsupported]`: `constant-array-size`

</details>

<details>
<summary>2 untested: function 2</summary>

- `the target's own probe is rejected: error: saturating_add is not implemented yet`: `addsat`
- `the target's own probe is rejected: error: saturating_sub is not implemented yet`: `subsat`

</details>

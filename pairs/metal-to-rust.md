# CrossTL translation matrix: Metal to Rust

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. The compute probes of its language constructs also ran on a runtime (256 on vulkan-lavapipe), compared with Rust's own probes. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 412 supported, 0 refused, 0 wrong, 3 untested.

## Gaps

<details>
<summary>3 untested: function 3</summary>

- `the target's own probe is rejected: error: Fdim not supported yet`: `fdim`
- `the target's own probe is rejected: error: saturating_add is not implemented yet`: `addsat`
- `the target's own probe is rejected: error: saturating_sub is not implemented yet`: `subsat`

</details>

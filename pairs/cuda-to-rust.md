# CrossTL translation matrix: CUDA to Rust

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native CUDA probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. The compute probes of its language constructs also ran on a runtime (204 on vulkan-lavapipe), compared with Rust's own probes. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 273 supported, 0 refused, 0 wrong, 4 untested.

## Gaps

<details>
<summary>4 untested: function 4</summary>

- `the target's own probe is rejected: error: Fdim not supported yet` (2): `fdim`, `fdimf`
- `the target's own probe is rejected: error: Hypot not supported yet` (2): `hypot`, `hypotf`

</details>

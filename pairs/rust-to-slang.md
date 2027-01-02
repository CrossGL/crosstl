# CrossTL translation matrix: Rust to Slang

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature Slang has too straight to Slang, and slangc checked the result. The harness recorded compute probe verdicts (462 on vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 481 supported, 0 refused, 0 wrong, 1 untested.

## Gaps

<details>
<summary>1 untested: function 1</summary>

- `untested in the rust input row: the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`

</details>

<details>
<summary>2 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (2): `read_clock_khr`, `read_clock_uvec2_khr`

</details>

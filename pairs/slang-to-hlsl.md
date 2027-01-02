# CrossTL translation matrix: Slang to HLSL

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Slang probe whose feature HLSL has too straight to HLSL, and dxc checked the result. The harness recorded compute probe verdicts (481 on vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 100.0 %: 540 supported, 0 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>17 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (13): `QuadAll`, `QuadAny`, `WaveMatch`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixExclusiveBitAnd`, `WaveMultiPrefixExclusiveBitOr`, `WaveMultiPrefixExclusiveBitXor`, `WaveMultiPrefixExclusiveProduct`, `WaveMultiPrefixExclusiveSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (2): `asfloat16`, `f32tof16_`
- `on vulkan-lavapipe, dxc writes no SPIR-V for the translation`: `InterlockedCompareExchangeFloatBitwise`
- `on vulkan-lavapipe, slangc and dxc write no SPIR-V for it`: `WaveMultiPrefixCountBits`

</details>

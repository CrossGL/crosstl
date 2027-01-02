# CrossTL translation matrix: Slang to Rust

Measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Slang probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. The harness recorded compute probe verdicts (441 on vulkan-lavapipe). [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 99.8 %: 468 supported, 1 refused, 0 wrong, 1 untested.

## Gaps

<details>
<summary>1 gaps: 1 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.rust-buffer-reference-unsupported: BufferReferenceUnsupportedError: 'cgl_pointer_half2' is a buffer reference, the N-bit address of a block in device memory (GL_EXT_buffer_reference), which rust output cannot hold; Vulkan GLSL, SPIR-V, Slang, Metal, CUDA, HIP and OpenCL C output can (target rust) [project.translate.rust-buffer-reference-unsupported]`: `InterlockedAddF16x2`

</details>

<details>
<summary>1 untested: function 1</summary>

- `the target's own probe is rejected: error: Fdim not supported yet`: `fdim`

</details>

<details>
<summary>11 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (6): `asfloat16`, `f32tof16_`, `unpackSnorm2x16ToHalf`, `unpackSnorm4x8ToHalf`, `unpackUnorm2x16ToHalf`, `unpackUnorm4x8ToHalf`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (4): `clock2x32ARB`, `clockARB`, `getRealtimeClock`, `getRealtimeClockLow`
- `on vulkan-lavapipe, its native probe did not run (invalid)`: `InterlockedCompareExchangeFloatBitwise`

</details>

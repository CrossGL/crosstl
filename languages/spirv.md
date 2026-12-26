<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# SPIR-V

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/spirv.rst) describes how CrossTL translates SPIR-V.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 580 | 0 | 0 | 3 | 468 on vulkan-lavapipe | spirv-val (SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9) |
| input | 100.0 % | 582 | 0 | 0 | 1 | 470 on vulkan-lavapipe | spirv-val (SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9) |

## Feature lists

- [SPIR-V GLSL.std.450 extended instruction grammar](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/extinst.glsl.std.450.grammar.json), pinned at `496543121ce6`
- [SPIR-V core grammar (execution models, capabilities, storage classes, instructions)](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/spirv.core.grammar.json), pinned at `496543121ce6`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 41/41 | 41/41 |
| control-flow | 62/62 | 62/62 |
| function | 199/199 | 201/201 |
| graphics | 73/73 | 73/73 |
| operator | 52/52 | 52/52 |
| resource | 69/69 | 69/69 |
| stage | 14/14 | 14/14 |
| type | 70/70 | 70/70 |

## Translation pairs

The cells of the translation matrix that translate SPIR-V straight to another language or another language straight to it, measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| SPIR-V | CUDA | [100.0 %](../pairs/spirv-to-cuda.md) | 264 | 0 | 0 | 2 | compile-only |
| SPIR-V | GLSL ES | [100.0 %](../pairs/spirv-to-gles.md) | 469 | 0 | 0 | 7 | compile-only |
| SPIR-V | GLSL | [100.0 %](../pairs/spirv-to-glsl.md) | 525 | 0 | 0 | 0 | yes |
| SPIR-V | HIP | [100.0 %](../pairs/spirv-to-hip.md) | 265 | 0 | 0 | 2 | compile-only |
| SPIR-V | HLSL | [100.0 %](../pairs/spirv-to-hlsl.md) | 444 | 0 | 0 | 0 | yes |
| SPIR-V | Metal | [100.0 %](../pairs/spirv-to-metal.md) | 425 | 0 | 0 | 9 | compile-only |
| SPIR-V | Mojo | [100.0 %](../pairs/spirv-to-mojo.md) | 246 | 0 | 0 | 2 | compile-only |
| SPIR-V | Rust | [100.0 %](../pairs/spirv-to-rust.md) | 462 | 0 | 0 | 0 | yes |
| SPIR-V | Slang | [99.6 %](../pairs/spirv-to-slang.md) | 485 | 2 | 0 | 0 | yes |
| SPIR-V | WebGL | [100.0 %](../pairs/spirv-to-webgl.md) | 20 | 0 | 0 | 0 | compile-only |
| SPIR-V | WGSL | [100.0 %](../pairs/spirv-to-wgsl.md) | 377 | 0 | 0 | 1 | yes |
| CUDA | SPIR-V | [100.0 %](../pairs/cuda-to-spirv.md) | 303 | 0 | 0 | 0 | yes |
| GLSL ES | SPIR-V | [100.0 %](../pairs/gles-to-spirv.md) | 482 | 0 | 0 | 7 | compile-only |
| GLSL | SPIR-V | [100.0 %](../pairs/glsl-to-spirv.md) | 541 | 0 | 0 | 0 | yes |
| HIP | SPIR-V | [100.0 %](../pairs/hip-to-spirv.md) | 304 | 0 | 0 | 0 | yes |
| HLSL | SPIR-V | [99.8 %](../pairs/hlsl-to-spirv.md) | 461 | 0 | 1 | 0 | yes |
| Metal | SPIR-V | [100.0 %](../pairs/metal-to-spirv.md) | 451 | 0 | 0 | 0 | yes |
| Mojo | SPIR-V | [93.7 %](../pairs/mojo-to-spirv.md) | 236 | 4 | 12 | 0 | yes |
| OpenCL C | SPIR-V | [100.0 %](../pairs/opencl-to-spirv.md) | 263 | 0 | 0 | 0 | yes |
| Rust | SPIR-V | [98.6 %](../pairs/rust-to-spirv.md) | 481 | 6 | 1 | 0 | yes |
| Slang | SPIR-V | [99.2 %](../pairs/slang-to-spirv.md) | 498 | 3 | 1 | 0 | yes |
| WebGL | SPIR-V | [100.0 %](../pairs/webgl-to-spirv.md) | 298 | 0 | 0 | 0 | compile-only |
| WGSL | SPIR-V | [100.0 %](../pairs/wgsl-to-spirv.md) | 378 | 0 | 0 | 1 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Untested, by reason:

- `alternative encoding of Frexp, chosen by the compiler`: `FrexpStruct`
- `alternative encoding of Modf, chosen by the compiler`: `ModfStruct`
- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

### Input

Untested, by reason:

- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# SPIR-V

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/spirv.rst) describes how CrossTL translates SPIR-V.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 574 | 0 | 0 | 3 | 423 on vulkan-lavapipe | spirv-val (SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9) |
| input | 100.0 % | 576 | 0 | 0 | 1 | 426 on vulkan-lavapipe | spirv-val (SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9) |

## Feature lists

- [SPIR-V GLSL.std.450 extended instruction grammar](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/extinst.glsl.std.450.grammar.json), pinned at `496543121ce6`
- [SPIR-V core grammar (execution models, capabilities, storage classes, instructions)](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/spirv.core.grammar.json), pinned at `496543121ce6`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 37/37 | 37/37 |
| control-flow | 62/62 | 62/62 |
| function | 199/199 | 201/201 |
| graphics | 73/73 | 73/73 |
| operator | 52/52 | 52/52 |
| resource | 67/67 | 67/67 |
| stage | 14/14 | 14/14 |
| type | 70/70 | 70/70 |

## Translation pairs

The cells of the translation matrix that translate SPIR-V straight to another language or another language straight to it, measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| SPIR-V | CUDA | [100.0 %](../pairs/spirv-to-cuda.md) | 258 | 0 | 0 | 2 | compile-only |
| SPIR-V | GLSL ES | [94.8 %](../pairs/spirv-to-gles.md) | 439 | 24 | 0 | 7 | compile-only |
| SPIR-V | GLSL | [100.0 %](../pairs/spirv-to-glsl.md) | 519 | 0 | 0 | 0 | yes |
| SPIR-V | HIP | [100.0 %](../pairs/spirv-to-hip.md) | 259 | 0 | 0 | 2 | compile-only |
| SPIR-V | HLSL | [95.7 %](../pairs/spirv-to-hlsl.md) | 419 | 13 | 6 | 0 | yes |
| SPIR-V | Metal | [100.0 %](../pairs/spirv-to-metal.md) | 419 | 0 | 0 | 9 | compile-only |
| SPIR-V | Mojo | [73.4 %](../pairs/spirv-to-mojo.md) | 177 | 18 | 46 | 2 | compile-only |
| SPIR-V | Rust | [68.2 %](../pairs/spirv-to-rust.md) | 304 | 135 | 7 | 10 | yes |
| SPIR-V | Slang | [93.3 %](../pairs/spirv-to-slang.md) | 449 | 18 | 14 | 0 | yes |
| SPIR-V | WebGL | [100.0 %](../pairs/spirv-to-webgl.md) | 20 | 0 | 0 | 0 | compile-only |
| SPIR-V | WGSL | [99.5 %](../pairs/spirv-to-wgsl.md) | 369 | 2 | 0 | 1 | yes |
| CUDA | SPIR-V | [98.0 %](../pairs/cuda-to-spirv.md) | 291 | 6 | 0 | 0 | compile-only |
| GLSL ES | SPIR-V | [100.0 %](../pairs/gles-to-spirv.md) | 476 | 0 | 0 | 7 | compile-only |
| GLSL | SPIR-V | [99.8 %](../pairs/glsl-to-spirv.md) | 534 | 1 | 0 | 0 | yes |
| HIP | SPIR-V | [97.7 %](../pairs/hip-to-spirv.md) | 291 | 7 | 0 | 0 | compile-only |
| HLSL | SPIR-V | [97.8 %](../pairs/hlsl-to-spirv.md) | 446 | 8 | 2 | 0 | yes |
| Metal | SPIR-V | [96.6 %](../pairs/metal-to-spirv.md) | 430 | 11 | 4 | 0 | compile-only |
| Mojo | SPIR-V | [70.4 %](../pairs/mojo-to-spirv.md) | 174 | 71 | 2 | 0 | compile-only |
| OpenCL C | SPIR-V | [96.1 %](../pairs/opencl-to-spirv.md) | 247 | 10 | 0 | 0 | compile-only |
| Rust | SPIR-V | [66.0 %](../pairs/rust-to-spirv.md) | 319 | 159 | 5 | 0 | yes |
| Slang | SPIR-V | [91.7 %](../pairs/slang-to-spirv.md) | 455 | 11 | 30 | 0 | yes |
| WebGL | SPIR-V | [99.7 %](../pairs/webgl-to-spirv.md) | 296 | 1 | 0 | 0 | compile-only |
| WGSL | SPIR-V | [98.9 %](../pairs/wgsl-to-spirv.md) | 368 | 4 | 0 | 1 | yes |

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

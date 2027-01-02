<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# SPIR-V

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/spirv.rst) describes how CrossTL translates SPIR-V.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 582 | 0 | 0 | 1 | 566 on vulkan-lavapipe | spirv-val (SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9) |
| input | 100.0 % | 582 | 0 | 0 | 1 | 566 on vulkan-lavapipe | spirv-val (SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9) |

## Feature lists

- [SPIR-V GLSL.std.450 extended instruction grammar](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/extinst.glsl.std.450.grammar.json), pinned at `496543121ce6`
- [SPIR-V core grammar (execution models, capabilities, storage classes, instructions)](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/spirv.core.grammar.json), pinned at `496543121ce6`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 41/41 | 41/41 |
| control-flow | 62/62 | 62/62 |
| function | 201/201 | 201/201 |
| graphics | 73/73 | 73/73 |
| operator | 52/52 | 52/52 |
| resource | 69/69 | 69/69 |
| stage | 14/14 | 14/14 |
| type | 70/70 | 70/70 |

## Translation pairs

The cells of the translation matrix that translate SPIR-V straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| SPIR-V | CUDA | [100.0 %](../pairs/spirv-to-cuda.md) | 266 | 0 | 0 | 0 | compile-only |
| SPIR-V | GLSL ES | [100.0 %](../pairs/spirv-to-gles.md) | 470 | 0 | 0 | 4 | yes |
| SPIR-V | GLSL | [100.0 %](../pairs/spirv-to-glsl.md) | 523 | 0 | 0 | 0 | yes |
| SPIR-V | HIP | [100.0 %](../pairs/spirv-to-hip.md) | 267 | 0 | 0 | 0 | compile-only |
| SPIR-V | HLSL | [100.0 %](../pairs/spirv-to-hlsl.md) | 441 | 0 | 0 | 0 | yes |
| SPIR-V | Metal | [100.0 %](../pairs/spirv-to-metal.md) | 434 | 0 | 0 | 0 | compile-only |
| SPIR-V | Mojo | [100.0 %](../pairs/spirv-to-mojo.md) | 249 | 0 | 0 | 0 | compile-only |
| SPIR-V | OpenCL C | [100.0 %](../pairs/spirv-to-opencl.md) | 276 | 0 | 0 | 0 | yes |
| SPIR-V | Rust | [100.0 %](../pairs/spirv-to-rust.md) | 463 | 0 | 0 | 0 | yes |
| SPIR-V | Slang | [100.0 %](../pairs/spirv-to-slang.md) | 484 | 0 | 0 | 0 | yes |
| SPIR-V | WebGL | [100.0 %](../pairs/spirv-to-webgl.md) | 20 | 0 | 0 | 0 | compile-only |
| SPIR-V | WGSL | [100.0 %](../pairs/spirv-to-wgsl.md) | 377 | 0 | 0 | 0 | yes |
| CUDA | SPIR-V | [100.0 %](../pairs/cuda-to-spirv.md) | 303 | 0 | 0 | 0 | yes |
| GLSL ES | SPIR-V | [100.0 %](../pairs/gles-to-spirv.md) | 483 | 0 | 0 | 4 | yes |
| GLSL | SPIR-V | [100.0 %](../pairs/glsl-to-spirv.md) | 539 | 0 | 0 | 0 | yes |
| HIP | SPIR-V | [100.0 %](../pairs/hip-to-spirv.md) | 304 | 0 | 0 | 0 | yes |
| HLSL | SPIR-V | [100.0 %](../pairs/hlsl-to-spirv.md) | 459 | 0 | 0 | 0 | yes |
| Metal | SPIR-V | [100.0 %](../pairs/metal-to-spirv.md) | 451 | 0 | 0 | 0 | yes |
| Mojo | SPIR-V | [100.0 %](../pairs/mojo-to-spirv.md) | 255 | 0 | 0 | 0 | yes |
| OpenCL C | SPIR-V | [100.0 %](../pairs/opencl-to-spirv.md) | 291 | 0 | 0 | 0 | yes |
| Rust | SPIR-V | [100.0 %](../pairs/rust-to-spirv.md) | 490 | 0 | 0 | 0 | yes |
| Slang | SPIR-V | [100.0 %](../pairs/slang-to-spirv.md) | 499 | 0 | 0 | 0 | yes |
| WebGL | SPIR-V | [100.0 %](../pairs/webgl-to-spirv.md) | 298 | 0 | 0 | 0 | compile-only |
| WGSL | SPIR-V | [100.0 %](../pairs/wgsl-to-spirv.md) | 378 | 0 | 0 | 0 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Untested, by reason:

- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

### Input

Untested, by reason:

- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

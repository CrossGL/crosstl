<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# Metal

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/metal.rst) describes how CrossTL translates Metal.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 554 | 0 | 0 | 0 | 490 on metal-apple | metal (Apple metal version 32023.921 (metalfe-32023.921.6)) |
| input | 100.0 % | 554 | 0 | 0 | 0 | 490 on metal-apple | metal (Apple metal version 32023.921 (metalfe-32023.921.6)) |

## Feature lists

- [Metal Shading Language 4.1 standard library, from Apple metal version 32023.918 (metalfe-32023.918.1)](https://github.com/CrossGL/crosstl/blob/a2e31652b89ac67cb2a64a2e500eaad003e16a4a/tools/coverage/features/metal.txt), kept in this repository

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 34/34 | 34/34 |
| control-flow | 62/62 | 62/62 |
| function | 224/224 | 224/224 |
| graphics | 45/45 | 45/45 |
| operator | 51/51 | 51/51 |
| resource | 64/64 | 64/64 |
| stage | 7/7 | 7/7 |
| type | 67/67 | 67/67 |

## Translation pairs

The cells of the translation matrix that translate Metal straight to another language or another language straight to it, measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| Metal | CUDA | [100.0 %](../pairs/metal-to-cuda.md) | 285 | 0 | 0 | 0 | compile-only |
| Metal | GLSL ES | [98.3 %](../pairs/metal-to-gles.md) | 397 | 7 | 0 | 9 | compile-only |
| Metal | GLSL | [99.8 %](../pairs/metal-to-glsl.md) | 432 | 1 | 0 | 3 | compile-only |
| Metal | HIP | [100.0 %](../pairs/metal-to-hip.md) | 286 | 0 | 0 | 0 | compile-only |
| Metal | HLSL | [99.7 %](../pairs/metal-to-hlsl.md) | 392 | 0 | 1 | 0 | compile-only |
| Metal | Mojo | [69.4 %](../pairs/metal-to-mojo.md) | 184 | 77 | 4 | 0 | compile-only |
| Metal | Rust | [69.1 %](../pairs/metal-to-rust.md) | 279 | 116 | 9 | 2 | compile-only |
| Metal | Slang | [95.9 %](../pairs/metal-to-slang.md) | 417 | 17 | 1 | 0 | compile-only |
| Metal | SPIR-V | [96.6 %](../pairs/metal-to-spirv.md) | 430 | 11 | 4 | 0 | compile-only |
| Metal | WebGL | [100.0 %](../pairs/metal-to-webgl.md) | 15 | 0 | 0 | 3 | compile-only |
| Metal | WGSL | [93.1 %](../pairs/metal-to-wgsl.md) | 337 | 25 | 0 | 1 | compile-only |
| CUDA | Metal | [100.0 %](../pairs/cuda-to-metal.md) | 268 | 0 | 0 | 0 | compile-only |
| GLSL ES | Metal | [100.0 %](../pairs/gles-to-metal.md) | 391 | 0 | 0 | 6 | compile-only |
| GLSL | Metal | [100.0 %](../pairs/glsl-to-metal.md) | 422 | 0 | 0 | 0 | compile-only |
| HIP | Metal | [99.6 %](../pairs/hip-to-metal.md) | 268 | 0 | 1 | 0 | compile-only |
| HLSL | Metal | [100.0 %](../pairs/hlsl-to-metal.md) | 386 | 0 | 0 | 0 | compile-only |
| Mojo | Metal | [69.5 %](../pairs/mojo-to-metal.md) | 178 | 76 | 2 | 0 | compile-only |
| OpenCL C | Metal | [98.6 %](../pairs/opencl-to-metal.md) | 273 | 2 | 2 | 0 | compile-only |
| Rust | Metal | [75.5 %](../pairs/rust-to-metal.md) | 314 | 74 | 28 | 2 | compile-only |
| Slang | Metal | [98.9 %](../pairs/slang-to-metal.md) | 433 | 4 | 1 | 0 | compile-only |
| SPIR-V | Metal | [100.0 %](../pairs/spirv-to-metal.md) | 419 | 0 | 0 | 9 | compile-only |
| WebGL | Metal | [100.0 %](../pairs/webgl-to-metal.md) | 261 | 0 | 0 | 0 | compile-only |
| WGSL | Metal | [99.4 %](../pairs/wgsl-to-metal.md) | 351 | 2 | 0 | 1 | compile-only |

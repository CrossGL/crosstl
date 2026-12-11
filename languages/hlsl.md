<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# HLSL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/directx.rst) describes how CrossTL translates HLSL.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 836 | 0 | 0 | 0 | 535 on d3d12-warp, 365 on vulkan-lavapipe | dxc (libdxcompiler.so: 1.9(5191-d355aa83)(1.9.0.5191)) |
| input | 100.0 % | 836 | 0 | 0 | 0 | 536 on d3d12-warp, 366 on vulkan-lavapipe | dxc (libdxcompiler.so: 1.9(5191-d355aa83)(1.9.0.5191)) |

## Feature lists

- [DXC v1.9.2602.24 intrinsic table](https://github.com/microsoft/DirectXShaderCompiler/blob/d355aa8364d34df3f0822ba0de8d1dfc75ae6f48/utils/hct/gen_intrin_main.txt), pinned at `d355aa8364d3`
- [DXC v1.10.2605.37 (Shader Model 6.10 preview) intrinsic table](https://github.com/microsoft/DirectXShaderCompiler/blob/c4d8f4f99aa221da58cd540bf2099a2889632ab6/utils/hct/gen_intrin_main.txt), pinned at `c4d8f4f99aa2`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 18/18 | 18/18 |
| control-flow | 62/62 | 62/62 |
| function | 205/205 | 205/205 |
| graphics | 63/63 | 63/63 |
| method | 291/291 | 291/291 |
| operator | 50/50 | 50/50 |
| resource | 67/67 | 67/67 |
| stage | 14/14 | 14/14 |
| type | 66/66 | 66/66 |

## Translation pairs

The cells of the translation matrix that translate HLSL straight to another language or another language straight to it, measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| HLSL | CUDA | [100.0 %](../pairs/hlsl-to-cuda.md) | 245 | 0 | 0 | 0 | compile-only |
| HLSL | GLSL ES | [94.6 %](../pairs/hlsl-to-gles.md) | 382 | 22 | 0 | 7 | compile-only |
| HLSL | GLSL | [100.0 %](../pairs/hlsl-to-glsl.md) | 449 | 0 | 0 | 0 | yes |
| HLSL | HIP | [100.0 %](../pairs/hlsl-to-hip.md) | 246 | 0 | 0 | 0 | compile-only |
| HLSL | Metal | [100.0 %](../pairs/hlsl-to-metal.md) | 386 | 0 | 0 | 0 | compile-only |
| HLSL | Mojo | [91.9 %](../pairs/hlsl-to-mojo.md) | 204 | 14 | 4 | 0 | compile-only |
| HLSL | Rust | [84.4 %](../pairs/hlsl-to-rust.md) | 470 | 73 | 14 | 0 | yes |
| HLSL | Slang | [98.3 %](../pairs/hlsl-to-slang.md) | 516 | 6 | 3 | 0 | yes |
| HLSL | SPIR-V | [97.8 %](../pairs/hlsl-to-spirv.md) | 446 | 8 | 2 | 0 | yes |
| HLSL | WebGL | [93.3 %](../pairs/hlsl-to-webgl.md) | 14 | 1 | 0 | 0 | compile-only |
| HLSL | WGSL | [88.1 %](../pairs/hlsl-to-wgsl.md) | 400 | 53 | 1 | 1 | yes |
| CUDA | HLSL | [100.0 %](../pairs/cuda-to-hlsl.md) | 270 | 0 | 0 | 0 | compile-only |
| GLSL ES | HLSL | [100.0 %](../pairs/gles-to-hlsl.md) | 387 | 0 | 0 | 7 | compile-only |
| GLSL | HLSL | [100.0 %](../pairs/glsl-to-hlsl.md) | 435 | 0 | 0 | 0 | yes |
| HIP | HLSL | [100.0 %](../pairs/hip-to-hlsl.md) | 271 | 0 | 0 | 0 | compile-only |
| Metal | HLSL | [99.7 %](../pairs/metal-to-hlsl.md) | 392 | 0 | 1 | 0 | compile-only |
| Mojo | HLSL | [73.0 %](../pairs/mojo-to-hlsl.md) | 162 | 59 | 1 | 0 | compile-only |
| Rust | HLSL | [64.4 %](../pairs/rust-to-hlsl.md) | 324 | 135 | 44 | 0 | yes |
| Slang | HLSL | [97.6 %](../pairs/slang-to-hlsl.md) | 524 | 11 | 2 | 0 | yes |
| SPIR-V | HLSL | [99.3 %](../pairs/spirv-to-hlsl.md) | 435 | 0 | 3 | 0 | yes |
| WebGL | HLSL | [100.0 %](../pairs/webgl-to-hlsl.md) | 257 | 0 | 0 | 0 | compile-only |
| WGSL | HLSL | [98.6 %](../pairs/wgsl-to-hlsl.md) | 349 | 2 | 3 | 1 | yes |

<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# HLSL

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/directx.rst) describes how CrossTL translates HLSL.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 842 | 0 | 0 | 0 | 571 on d3d12-warp, 620 on vulkan-lavapipe | dxc (libdxcompiler.so: 1.9(5191-d355aa83)(1.9.0.5191)) |
| input | 100.0 % | 842 | 0 | 0 | 0 | 571 on d3d12-warp, 620 on vulkan-lavapipe | dxc (libdxcompiler.so: 1.9(5191-d355aa83)(1.9.0.5191)) |

## Feature lists

- [DXC v1.9.2602.24 intrinsic table](https://github.com/microsoft/DirectXShaderCompiler/blob/d355aa8364d34df3f0822ba0de8d1dfc75ae6f48/utils/hct/gen_intrin_main.txt), pinned at `d355aa8364d3`
- [DXC v1.10.2605.37 (Shader Model 6.10 preview) intrinsic table](https://github.com/microsoft/DirectXShaderCompiler/blob/c4d8f4f99aa221da58cd540bf2099a2889632ab6/utils/hct/gen_intrin_main.txt), pinned at `c4d8f4f99aa2`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 22/22 | 22/22 |
| control-flow | 62/62 | 62/62 |
| function | 205/205 | 205/205 |
| graphics | 63/63 | 63/63 |
| method | 291/291 | 291/291 |
| operator | 50/50 | 50/50 |
| resource | 69/69 | 69/69 |
| stage | 14/14 | 14/14 |
| type | 66/66 | 66/66 |

## Translation pairs

The cells of the translation matrix that translate HLSL straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| HLSL | CUDA | [100.0 %](../pairs/hlsl-to-cuda.md) | 250 | 0 | 0 | 0 | compile-only |
| HLSL | GLSL ES | [99.8 %](../pairs/hlsl-to-gles.md) | 409 | 1 | 0 | 4 | yes |
| HLSL | GLSL | [100.0 %](../pairs/hlsl-to-glsl.md) | 452 | 0 | 0 | 0 | yes |
| HLSL | HIP | [100.0 %](../pairs/hlsl-to-hip.md) | 251 | 0 | 0 | 0 | compile-only |
| HLSL | Metal | [100.0 %](../pairs/hlsl-to-metal.md) | 391 | 0 | 0 | 0 | compile-only |
| HLSL | Mojo | [100.0 %](../pairs/hlsl-to-mojo.md) | 230 | 0 | 0 | 0 | compile-only |
| HLSL | OpenCL C | [100.0 %](../pairs/hlsl-to-opencl.md) | 260 | 0 | 0 | 0 | yes |
| HLSL | Rust | [100.0 %](../pairs/hlsl-to-rust.md) | 563 | 0 | 0 | 0 | yes |
| HLSL | Slang | [100.0 %](../pairs/hlsl-to-slang.md) | 528 | 0 | 0 | 0 | yes |
| HLSL | SPIR-V | [100.0 %](../pairs/hlsl-to-spirv.md) | 459 | 0 | 0 | 0 | yes |
| HLSL | WebGL | [100.0 %](../pairs/hlsl-to-webgl.md) | 15 | 0 | 0 | 0 | yes |
| HLSL | WGSL | [96.9 %](../pairs/hlsl-to-wgsl.md) | 444 | 14 | 0 | 0 | yes |
| CUDA | HLSL | [100.0 %](../pairs/cuda-to-hlsl.md) | 275 | 0 | 0 | 0 | yes |
| GLSL ES | HLSL | [100.0 %](../pairs/gles-to-hlsl.md) | 393 | 0 | 0 | 4 | yes |
| GLSL | HLSL | [100.0 %](../pairs/glsl-to-hlsl.md) | 438 | 0 | 0 | 0 | yes |
| HIP | HLSL | [100.0 %](../pairs/hip-to-hlsl.md) | 276 | 0 | 0 | 0 | yes |
| Metal | HLSL | [100.0 %](../pairs/metal-to-hlsl.md) | 398 | 0 | 0 | 0 | yes |
| Mojo | HLSL | [100.0 %](../pairs/mojo-to-hlsl.md) | 229 | 0 | 0 | 0 | yes |
| OpenCL C | HLSL | [100.0 %](../pairs/opencl-to-hlsl.md) | 272 | 0 | 0 | 0 | yes |
| Rust | HLSL | [100.0 %](../pairs/rust-to-hlsl.md) | 506 | 0 | 0 | 0 | yes |
| Slang | HLSL | [100.0 %](../pairs/slang-to-hlsl.md) | 540 | 0 | 0 | 0 | yes |
| SPIR-V | HLSL | [100.0 %](../pairs/spirv-to-hlsl.md) | 441 | 0 | 0 | 0 | yes |
| WebGL | HLSL | [100.0 %](../pairs/webgl-to-hlsl.md) | 258 | 0 | 0 | 0 | compile-only |
| WGSL | HLSL | [100.0 %](../pairs/wgsl-to-hlsl.md) | 358 | 0 | 0 | 0 | yes |

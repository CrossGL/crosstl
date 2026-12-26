<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# GLSL

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/glsl.rst) describes how CrossTL translates GLSL.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 619 | 0 | 0 | 0 | 402 on opengl-llvmpipe, 89 on vulkan-lavapipe; 74 linked in opengl-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |
| input | 100.0 % | 619 | 0 | 0 | 0 | 402 on opengl-llvmpipe, 89 on vulkan-lavapipe; 74 linked in opengl-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |

## Feature lists

- [GLSL 4.60 specification, chapter 8 (built-in functions)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/chapters/builtinfunctions.adoc), pinned at `0099bf83b028`
- [GL_EXT_shader_quad_control (quad votes)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/ext/GLSL_EXT_shader_quad_control.txt), pinned at `0099bf83b028`
- [GL_KHR_shader_subgroup (section 8.18, shader invocation group functions)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/khr/GL_KHR_shader_subgroup.txt), pinned at `0099bf83b028`
- [GL_NV_shader_subgroup_partitioned (partitioned subgroup operations)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/nv/GL_NV_shader_subgroup_partitioned.txt), pinned at `0099bf83b028`
- [GL_KHR_shader_subgroup_rotate (subgroup rotations)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/khr/GL_KHR_shader_subgroup_rotate.txt), pinned at `0099bf83b028`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 41/41 | 41/41 |
| control-flow | 59/59 | 59/59 |
| function | 251/251 | 251/251 |
| graphics | 69/69 | 69/69 |
| operator | 51/51 | 51/51 |
| resource | 69/69 | 69/69 |
| stage | 14/14 | 14/14 |
| type | 65/65 | 65/65 |

## Translation pairs

The cells of the translation matrix that translate GLSL straight to another language or another language straight to it, measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| GLSL | CUDA | [100.0 %](../pairs/glsl-to-cuda.md) | 259 | 0 | 0 | 0 | compile-only |
| GLSL | GLSL ES | [100.0 %](../pairs/glsl-to-gles.md) | 553 | 0 | 0 | 7 | compile-only |
| GLSL | HIP | [100.0 %](../pairs/glsl-to-hip.md) | 260 | 0 | 0 | 0 | compile-only |
| GLSL | HLSL | [100.0 %](../pairs/glsl-to-hlsl.md) | 441 | 0 | 0 | 0 | yes |
| GLSL | Metal | [100.0 %](../pairs/glsl-to-metal.md) | 428 | 0 | 0 | 0 | compile-only |
| GLSL | Mojo | [100.0 %](../pairs/glsl-to-mojo.md) | 242 | 0 | 0 | 0 | compile-only |
| GLSL | Rust | [99.1 %](../pairs/glsl-to-rust.md) | 465 | 3 | 1 | 0 | yes |
| GLSL | Slang | [99.4 %](../pairs/glsl-to-slang.md) | 502 | 3 | 0 | 0 | yes |
| GLSL | SPIR-V | [100.0 %](../pairs/glsl-to-spirv.md) | 541 | 0 | 0 | 0 | yes |
| GLSL | WebGL | [100.0 %](../pairs/glsl-to-webgl.md) | 22 | 0 | 0 | 0 | compile-only |
| GLSL | WGSL | [99.7 %](../pairs/glsl-to-wgsl.md) | 378 | 1 | 0 | 1 | yes |
| CUDA | GLSL | [100.0 %](../pairs/cuda-to-glsl.md) | 291 | 0 | 0 | 0 | yes |
| GLSL ES | GLSL | [100.0 %](../pairs/gles-to-glsl.md) | 550 | 0 | 0 | 7 | compile-only |
| HIP | GLSL | [100.0 %](../pairs/hip-to-glsl.md) | 292 | 0 | 0 | 0 | yes |
| HLSL | GLSL | [100.0 %](../pairs/hlsl-to-glsl.md) | 455 | 0 | 0 | 0 | yes |
| Metal | GLSL | [99.8 %](../pairs/metal-to-glsl.md) | 438 | 0 | 1 | 3 | yes |
| Mojo | GLSL | [93.1 %](../pairs/mojo-to-glsl.md) | 229 | 6 | 11 | 0 | yes |
| OpenCL C | GLSL | [100.0 %](../pairs/opencl-to-glsl.md) | 257 | 0 | 0 | 0 | yes |
| Rust | GLSL | [98.2 %](../pairs/rust-to-glsl.md) | 485 | 6 | 3 | 0 | yes |
| Slang | GLSL | [99.2 %](../pairs/slang-to-glsl.md) | 517 | 3 | 1 | 0 | yes |
| SPIR-V | GLSL | [100.0 %](../pairs/spirv-to-glsl.md) | 525 | 0 | 0 | 0 | yes |
| WebGL | GLSL | [100.0 %](../pairs/webgl-to-glsl.md) | 299 | 0 | 0 | 0 | compile-only |
| WGSL | GLSL | [100.0 %](../pairs/wgsl-to-glsl.md) | 377 | 0 | 0 | 1 | yes |

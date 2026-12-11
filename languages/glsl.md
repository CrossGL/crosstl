<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# GLSL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/glsl.rst) describes how CrossTL translates GLSL.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 613 | 0 | 0 | 0 | 396 on opengl-llvmpipe, 84 on vulkan-lavapipe; 73 linked in opengl-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |
| input | 100.0 % | 613 | 0 | 0 | 0 | 396 on opengl-llvmpipe, 84 on vulkan-lavapipe; 73 linked in opengl-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |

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
| compute | 37/37 | 37/37 |
| control-flow | 59/59 | 59/59 |
| function | 251/251 | 251/251 |
| graphics | 69/69 | 69/69 |
| operator | 51/51 | 51/51 |
| resource | 67/67 | 67/67 |
| stage | 14/14 | 14/14 |
| type | 65/65 | 65/65 |

## Translation pairs

The cells of the translation matrix that translate GLSL straight to another language or another language straight to it, measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| GLSL | CUDA | [100.0 %](../pairs/glsl-to-cuda.md) | 253 | 0 | 0 | 0 | compile-only |
| GLSL | GLSL ES | [99.8 %](../pairs/glsl-to-gles.md) | 546 | 1 | 0 | 7 | compile-only |
| GLSL | HIP | [100.0 %](../pairs/glsl-to-hip.md) | 254 | 0 | 0 | 0 | compile-only |
| GLSL | HLSL | [100.0 %](../pairs/glsl-to-hlsl.md) | 435 | 0 | 0 | 0 | yes |
| GLSL | Metal | [100.0 %](../pairs/glsl-to-metal.md) | 422 | 0 | 0 | 0 | compile-only |
| GLSL | Mojo | [94.9 %](../pairs/glsl-to-mojo.md) | 225 | 11 | 1 | 0 | compile-only |
| GLSL | Rust | [76.2 %](../pairs/glsl-to-rust.md) | 353 | 34 | 76 | 0 | yes |
| GLSL | Slang | [97.4 %](../pairs/glsl-to-slang.md) | 486 | 13 | 0 | 0 | yes |
| GLSL | SPIR-V | [99.8 %](../pairs/glsl-to-spirv.md) | 534 | 1 | 0 | 0 | yes |
| GLSL | WebGL | [100.0 %](../pairs/glsl-to-webgl.md) | 22 | 0 | 0 | 0 | compile-only |
| GLSL | WGSL | [97.9 %](../pairs/glsl-to-wgsl.md) | 365 | 5 | 3 | 1 | yes |
| CUDA | GLSL | [100.0 %](../pairs/cuda-to-glsl.md) | 285 | 0 | 0 | 0 | compile-only |
| GLSL ES | GLSL | [100.0 %](../pairs/gles-to-glsl.md) | 544 | 0 | 0 | 7 | compile-only |
| HIP | GLSL | [100.0 %](../pairs/hip-to-glsl.md) | 286 | 0 | 0 | 0 | compile-only |
| HLSL | GLSL | [100.0 %](../pairs/hlsl-to-glsl.md) | 449 | 0 | 0 | 0 | yes |
| Metal | GLSL | [99.8 %](../pairs/metal-to-glsl.md) | 432 | 1 | 0 | 3 | compile-only |
| Mojo | GLSL | [65.1 %](../pairs/mojo-to-glsl.md) | 157 | 68 | 16 | 0 | compile-only |
| OpenCL C | GLSL | [99.2 %](../pairs/opencl-to-glsl.md) | 249 | 2 | 0 | 0 | compile-only |
| Rust | GLSL | [67.9 %](../pairs/rust-to-glsl.md) | 332 | 144 | 13 | 0 | yes |
| Slang | GLSL | [97.7 %](../pairs/slang-to-glsl.md) | 503 | 7 | 5 | 0 | yes |
| SPIR-V | GLSL | [100.0 %](../pairs/spirv-to-glsl.md) | 519 | 0 | 0 | 0 | yes |
| WebGL | GLSL | [100.0 %](../pairs/webgl-to-glsl.md) | 298 | 0 | 0 | 0 | compile-only |
| WGSL | GLSL | [98.1 %](../pairs/wgsl-to-glsl.md) | 364 | 7 | 0 | 1 | yes |

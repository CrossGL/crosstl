# CrossTL coverage

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml), which publishes this file on every push to `main` and nightly. Run `python -m tools.coverage run` to measure locally.

Every feature in a pinned upstream feature list gets a generated probe. For output, CrossTL translates a CrossGL probe to the language; for input, it imports a native probe and translates it back. The native SPIR-V probe is the module glslang compiles the GLSL probe to, and its round trip must keep the feature's instruction. The language's reference tool then validates the result:

- **supported**: the reference tool accepts the translation, which keeps the built-ins and decorations the feature needs once compiled and, where it runs, computes what the native probe computes;
- **refused**: CrossTL rejects the feature with a diagnostic;
- **wrong**: CrossTL produces output the reference tool rejects, that loses a built-in or decoration the feature needs or that computes other results, writes a placeholder comment in place of the feature, or fails without a diagnostic;
- **untested**: no probe can be built for the feature yet, or the reference tool rejects the probe itself.

Score = supported / (supported + refused + wrong). Untested features are shown separately and do not count. The CrossGL IR row covers the union of every language's output features, merged into semantic features through the SPIR-V each native probe lowers to; a semantic feature is expressible when its CrossGL probe translates correctly to at least one language that has it, or to valid SPIR-V that lowers to the same semantic feature.

The Executed column counts the compute probes that also ran on a runtime of Core's conformance harness, on the GPU or on Mesa's software drivers. A supported compute probe whose translation reads the native probe's input buffers runs next to the native probe on the same inputs, and a translation that binds other resources or writes other results is wrong. HLSL, Slang, WGSL and Rust probes run as the SPIR-V their reference compiler writes for them, and so do GLSL probes that llvmpipe's OpenGL rejects. HLSL probes also run as HLSL on Direct3D 12 WARP, and a row that ran on more than one runtime counts its probes per runtime; a probe that diverges on either is wrong. The harness has no runtime for the language of a compile-only row, so the reference tool alone decides its score; 0 means that no supported probe of the row could run. A linked count is of the GLSL graphics probes and of every GLSL ES and WebGL probe whose native probe and translation Mesa's llvmpipe compiled and linked, each stage alone as a separable program, in an OpenGL 4.5 or OpenGL ES 3.2 context; a translation the driver rejects or cannot link where the native probe links is wrong.

| Language | Direction | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| CUDA | output | 100.0 % | 733 | 0 | 0 | 0 | compile-only |
| CUDA | input | 100.0 % | 733 | 0 | 0 | 0 | compile-only |
| GLSL ES | output | 100.0 % | 550 | 0 | 0 | 7 | 438 linked in opengles-llvmpipe |
| GLSL ES | input | 100.0 % | 550 | 0 | 0 | 7 | 438 linked in opengles-llvmpipe |
| GLSL | output | 100.0 % | 619 | 0 | 0 | 0 | 402 on opengl-llvmpipe, 89 on vulkan-lavapipe; 74 linked in opengl-llvmpipe |
| GLSL | input | 100.0 % | 619 | 0 | 0 | 0 | 402 on opengl-llvmpipe, 89 on vulkan-lavapipe; 74 linked in opengl-llvmpipe |
| HIP | output | 100.0 % | 582 | 0 | 0 | 0 | compile-only |
| HIP | input | 100.0 % | 582 | 0 | 0 | 0 | compile-only |
| HLSL | output | 100.0 % | 842 | 0 | 0 | 0 | 545 on d3d12-warp, 489 on vulkan-lavapipe |
| HLSL | input | 100.0 % | 842 | 0 | 0 | 0 | 545 on d3d12-warp, 489 on vulkan-lavapipe |
| Metal | output | 100.0 % | 560 | 0 | 0 | 0 | 496 on metal-apple |
| Metal | input | 100.0 % | 560 | 0 | 0 | 0 | 496 on metal-apple |
| Mojo | output | 93.2 % | 313 | 23 | 0 | 0 | compile-only |
| Mojo | input | 94.3 % | 317 | 19 | 0 | 0 | compile-only |
| OpenCL C | output | not measured | | | | | |
| OpenCL C | input | 94.8 % | 713 | 39 | 0 | 0 | compile-only |
| Rust | output | 96.0 % | 884 | 37 | 0 | 11 | 677 on vulkan-lavapipe |
| Rust | input | 98.5 % | 907 | 13 | 1 | 11 | 704 on vulkan-lavapipe |
| Slang | output | 97.9 % | 698 | 15 | 0 | 9 | 490 on vulkan-lavapipe |
| Slang | input | 98.5 % | 702 | 11 | 0 | 9 | 492 on vulkan-lavapipe |
| SPIR-V | output | 100.0 % | 580 | 0 | 0 | 3 | 468 on vulkan-lavapipe |
| SPIR-V | input | 100.0 % | 582 | 0 | 0 | 1 | 470 on vulkan-lavapipe |
| WebGL | output | 100.0 % | 299 | 0 | 0 | 0 | 299 linked in opengles-llvmpipe |
| WebGL | input | 100.0 % | 299 | 0 | 0 | 0 | 299 linked in opengles-llvmpipe |
| WGSL | output | 100.0 % | 417 | 0 | 0 | 1 | 374 on vulkan-lavapipe |
| WGSL | input | 100.0 % | 417 | 0 | 0 | 1 | 378 on vulkan-lavapipe |
| CrossGL IR | expressiveness | 96.7 % | 1627 | 56 | 0 | 18 |  |

OpenCL C output is not measured: the OpenCL C generator has no output probes yet.

Each language also has [a page of its own](languages/index.md) with its scores by category, the translation matrix cells it is the source or target of, and its gaps.

## Translation matrix

CrossTL translates a file of one language straight to another: the source language's frontend imports it to CrossGL and the target language's code generator writes it out. A cell measures this for the features of the source's input row that the target has too, matched by the semantic feature the CrossGL IR row groups features by. CrossTL translates the source's native probe to the target in one call, and the target's reference tool checks the result as it checks the target's output row. WebGL has no storage buffers, so a cell into WebGL translates a probe of a function that reads uniform arrays instead, once the source's own tool accepts it. A feature that the source's input row leaves untested is untested in the source's cells, and so is a stage whose modes the source leaves to the pipeline while the target states them in the shader (Metal tessellation into GLSL). Where both languages lower to SPIR-V (GLSL, HLSL, Rust, Slang, SPIR-V and WGSL), the native probe and its translation also run on the same runtime and must compute the same results. No runtime here runs a Metal, CUDA, HIP, OpenCL C or Mojo probe beside a translation, so into those languages a language construct's translation runs with the target's own probe of the construct instead, and the other features are only compiled. A cell into any other language is compile-only.

Rows are source languages and columns are target languages. Each score links to the cell's gaps. A score in italics is the source's input row, which translates back into the source language (OpenCL C into HLSL), `none` marks two languages that share no feature, and an empty cell was not measured. The Coverage workflow measures the matrix nightly and whenever a push to main finds it more than 6 hours old; this one was measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z.

| Source \ Target | CUDA | GLSL ES | GLSL | HIP | HLSL | Metal | Mojo | Rust | Slang | SPIR-V | WebGL | WGSL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA | *100.0 %* | [100.0 %](pairs/cuda-to-gles.md) | [100.0 %](pairs/cuda-to-glsl.md) | [100.0 %](pairs/cuda-to-hip.md) | [100.0 %](pairs/cuda-to-hlsl.md) | [100.0 %](pairs/cuda-to-metal.md) | [100.0 %](pairs/cuda-to-mojo.md) | [100.0 %](pairs/cuda-to-rust.md) | [100.0 %](pairs/cuda-to-slang.md) | [100.0 %](pairs/cuda-to-spirv.md) | none | [100.0 %](pairs/cuda-to-wgsl.md) |
| GLSL ES | [100.0 %](pairs/gles-to-cuda.md) | *100.0 %* | [100.0 %](pairs/gles-to-glsl.md) | [100.0 %](pairs/gles-to-hip.md) | [100.0 %](pairs/gles-to-hlsl.md) | [100.0 %](pairs/gles-to-metal.md) | [100.0 %](pairs/gles-to-mojo.md) | [99.3 %](pairs/gles-to-rust.md) | [100.0 %](pairs/gles-to-slang.md) | [100.0 %](pairs/gles-to-spirv.md) | [100.0 %](pairs/gles-to-webgl.md) | [100.0 %](pairs/gles-to-wgsl.md) |
| GLSL | [100.0 %](pairs/glsl-to-cuda.md) | [100.0 %](pairs/glsl-to-gles.md) | *100.0 %* | [100.0 %](pairs/glsl-to-hip.md) | [100.0 %](pairs/glsl-to-hlsl.md) | [100.0 %](pairs/glsl-to-metal.md) | [100.0 %](pairs/glsl-to-mojo.md) | [99.1 %](pairs/glsl-to-rust.md) | [99.4 %](pairs/glsl-to-slang.md) | [100.0 %](pairs/glsl-to-spirv.md) | [100.0 %](pairs/glsl-to-webgl.md) | [99.7 %](pairs/glsl-to-wgsl.md) |
| HIP | [100.0 %](pairs/hip-to-cuda.md) | [100.0 %](pairs/hip-to-gles.md) | [100.0 %](pairs/hip-to-glsl.md) | *100.0 %* | [100.0 %](pairs/hip-to-hlsl.md) | [99.6 %](pairs/hip-to-metal.md) | [100.0 %](pairs/hip-to-mojo.md) | [100.0 %](pairs/hip-to-rust.md) | [100.0 %](pairs/hip-to-slang.md) | [100.0 %](pairs/hip-to-spirv.md) | none | [100.0 %](pairs/hip-to-wgsl.md) |
| HLSL | [100.0 %](pairs/hlsl-to-cuda.md) | [99.3 %](pairs/hlsl-to-gles.md) | [100.0 %](pairs/hlsl-to-glsl.md) | [100.0 %](pairs/hlsl-to-hip.md) | *100.0 %* | [100.0 %](pairs/hlsl-to-metal.md) | [99.1 %](pairs/hlsl-to-mojo.md) | [85.9 %](pairs/hlsl-to-rust.md) | [99.8 %](pairs/hlsl-to-slang.md) | [99.8 %](pairs/hlsl-to-spirv.md) | [100.0 %](pairs/hlsl-to-webgl.md) | [93.9 %](pairs/hlsl-to-wgsl.md) |
| Metal | [100.0 %](pairs/metal-to-cuda.md) | [99.0 %](pairs/metal-to-gles.md) | [99.8 %](pairs/metal-to-glsl.md) | [100.0 %](pairs/metal-to-hip.md) | [100.0 %](pairs/metal-to-hlsl.md) | *100.0 %* | [100.0 %](pairs/metal-to-mojo.md) | [99.3 %](pairs/metal-to-rust.md) | [99.5 %](pairs/metal-to-slang.md) | [100.0 %](pairs/metal-to-spirv.md) | [100.0 %](pairs/metal-to-webgl.md) | [98.1 %](pairs/metal-to-wgsl.md) |
| Mojo | [99.2 %](pairs/mojo-to-cuda.md) | [97.5 %](pairs/mojo-to-gles.md) | [93.1 %](pairs/mojo-to-glsl.md) | [99.2 %](pairs/mojo-to-hip.md) | [92.5 %](pairs/mojo-to-hlsl.md) | [96.2 %](pairs/mojo-to-metal.md) | *94.3 %* | [93.5 %](pairs/mojo-to-rust.md) | [95.5 %](pairs/mojo-to-slang.md) | [93.7 %](pairs/mojo-to-spirv.md) | none | [93.5 %](pairs/mojo-to-wgsl.md) |
| OpenCL C | [100.0 %](pairs/opencl-to-cuda.md) | [100.0 %](pairs/opencl-to-gles.md) | [100.0 %](pairs/opencl-to-glsl.md) | [100.0 %](pairs/opencl-to-hip.md) | *94.8 %* | [100.0 %](pairs/opencl-to-metal.md) | [100.0 %](pairs/opencl-to-mojo.md) | [96.5 %](pairs/opencl-to-rust.md) | [99.6 %](pairs/opencl-to-slang.md) | [100.0 %](pairs/opencl-to-spirv.md) | none | [100.0 %](pairs/opencl-to-wgsl.md) |
| Rust | [99.2 %](pairs/rust-to-cuda.md) | [98.9 %](pairs/rust-to-gles.md) | [98.2 %](pairs/rust-to-glsl.md) | [99.3 %](pairs/rust-to-hip.md) | [98.2 %](pairs/rust-to-hlsl.md) | [98.3 %](pairs/rust-to-metal.md) | [100.0 %](pairs/rust-to-mojo.md) | *98.5 %* | [99.0 %](pairs/rust-to-slang.md) | [98.6 %](pairs/rust-to-spirv.md) | [100.0 %](pairs/rust-to-webgl.md) | [98.4 %](pairs/rust-to-wgsl.md) |
| Slang | [99.6 %](pairs/slang-to-cuda.md) | [99.2 %](pairs/slang-to-gles.md) | [99.2 %](pairs/slang-to-glsl.md) | [99.3 %](pairs/slang-to-hip.md) | [99.1 %](pairs/slang-to-hlsl.md) | [99.3 %](pairs/slang-to-metal.md) | [99.6 %](pairs/slang-to-mojo.md) | [97.7 %](pairs/slang-to-rust.md) | *98.5 %* | [99.2 %](pairs/slang-to-spirv.md) | [94.1 %](pairs/slang-to-webgl.md) | [99.2 %](pairs/slang-to-wgsl.md) |
| SPIR-V | [100.0 %](pairs/spirv-to-cuda.md) | [100.0 %](pairs/spirv-to-gles.md) | [100.0 %](pairs/spirv-to-glsl.md) | [100.0 %](pairs/spirv-to-hip.md) | [100.0 %](pairs/spirv-to-hlsl.md) | [100.0 %](pairs/spirv-to-metal.md) | [100.0 %](pairs/spirv-to-mojo.md) | [100.0 %](pairs/spirv-to-rust.md) | [99.6 %](pairs/spirv-to-slang.md) | *100.0 %* | [100.0 %](pairs/spirv-to-webgl.md) | [100.0 %](pairs/spirv-to-wgsl.md) |
| WebGL | [0.0 %](pairs/webgl-to-cuda.md) | [100.0 %](pairs/webgl-to-gles.md) | [100.0 %](pairs/webgl-to-glsl.md) | [0.0 %](pairs/webgl-to-hip.md) | [100.0 %](pairs/webgl-to-hlsl.md) | [100.0 %](pairs/webgl-to-metal.md) | [100.0 %](pairs/webgl-to-mojo.md) | [98.8 %](pairs/webgl-to-rust.md) | [100.0 %](pairs/webgl-to-slang.md) | [100.0 %](pairs/webgl-to-spirv.md) | *100.0 %* | [100.0 %](pairs/webgl-to-wgsl.md) |
| WGSL | [100.0 %](pairs/wgsl-to-cuda.md) | [100.0 %](pairs/wgsl-to-gles.md) | [100.0 %](pairs/wgsl-to-glsl.md) | [100.0 %](pairs/wgsl-to-hip.md) | [100.0 %](pairs/wgsl-to-hlsl.md) | [99.7 %](pairs/wgsl-to-metal.md) | [100.0 %](pairs/wgsl-to-mojo.md) | [100.0 %](pairs/wgsl-to-rust.md) | [100.0 %](pairs/wgsl-to-slang.md) | [100.0 %](pairs/wgsl-to-spirv.md) | [100.0 %](pairs/wgsl-to-webgl.md) | *100.0 %* |

## Trend

![CrossTL coverage over time per language and direction](trend.svg)

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones. Untested features are left out, and a blank cell means none of the category's features could be measured.

| Language | Direction | compute | control-flow | function | graphics | method | operator | resource | stage | type |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA | output | 31/31 | 60/60 | 512/512 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| CUDA | input | 31/31 | 60/60 | 512/512 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| GLSL ES | output | 41/41 | 59/59 | 225/225 | 41/41 | | 51/51 | 65/65 | 6/6 | 62/62 |
| GLSL ES | input | 41/41 | 59/59 | 225/225 | 41/41 | | 51/51 | 65/65 | 6/6 | 62/62 |
| GLSL | output | 41/41 | 59/59 | 251/251 | 69/69 | | 51/51 | 69/69 | 14/14 | 65/65 |
| GLSL | input | 41/41 | 59/59 | 251/251 | 69/69 | | 51/51 | 69/69 | 14/14 | 65/65 |
| HIP | output | 31/31 | 60/60 | 361/361 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| HIP | input | 31/31 | 60/60 | 361/361 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| HLSL | output | 22/22 | 62/62 | 205/205 | 63/63 | 291/291 | 50/50 | 69/69 | 14/14 | 66/66 |
| HLSL | input | 22/22 | 62/62 | 205/205 | 63/63 | 291/291 | 50/50 | 69/69 | 14/14 | 66/66 |
| Metal | output | 38/38 | 62/62 | 224/224 | 45/45 | | 51/51 | 66/66 | 7/7 | 67/67 |
| Metal | input | 38/38 | 62/62 | 224/224 | 45/45 | | 51/51 | 66/66 | 7/7 | 67/67 |
| Mojo | output | 28/28 | 47/47 | 112/135 | | | 42/42 | 31/31 | 1/1 | 52/52 |
| Mojo | input | 28/28 | 47/47 | 120/135 | | | 42/42 | 31/31 | 1/1 | 48/52 |
| OpenCL C | input | 30/31 | 57/57 | 478/515 | | | 44/44 | 47/47 | 1/1 | 56/57 |
| Rust | output | 29/29 | 54/54 | 547/584 | 64/64 | | 47/47 | 64/64 | 14/14 | 65/65 |
| Rust | input | 29/29 | 54/54 | 572/584 | 64/64 | | 47/47 | 62/64 | 14/14 | 65/65 |
| Slang | output | 37/37 | 62/62 | 329/343 | 66/67 | | 51/51 | 69/69 | 14/14 | 70/70 |
| Slang | input | 37/37 | 62/62 | 333/343 | 66/67 | | 51/51 | 69/69 | 14/14 | 70/70 |
| SPIR-V | output | 41/41 | 62/62 | 199/199 | 73/73 | | 52/52 | 69/69 | 14/14 | 70/70 |
| SPIR-V | input | 41/41 | 62/62 | 201/201 | 73/73 | | 52/52 | 69/69 | 14/14 | 70/70 |
| WebGL | output | | 58/58 | 89/89 | 12/12 | | 50/50 | 33/33 | 2/2 | 55/55 |
| WebGL | input | | 58/58 | 89/89 | 12/12 | | 50/50 | 33/33 | 2/2 | 55/55 |
| WGSL | output | 34/34 | 56/56 | 145/145 | 16/16 | | 48/48 | 59/59 | 3/3 | 56/56 |
| WGSL | input | 34/34 | 56/56 | 145/145 | 16/16 | | 48/48 | 59/59 | 3/3 | 56/56 |
| CrossGL IR | expressiveness | 41/41 | 62/62 | 1131/1187 | 73/73 | 113/113 | 52/52 | 69/69 | 14/14 | 72/72 |

## Feature lists

| Language | Feature list | Pinned at |
|---|---|---|
| CUDA | [LLVM 23.1.3 device-side CUDA Math API wrappers](https://github.com/llvm/llvm-project/blob/0d261d1ca552c95a8f007e061c787ac7132fbcbc/clang/lib/Headers/__clang_cuda_math.h) | `0d261d1ca552` |
| CUDA | [LLVM 23.1.3 CUDA intrinsic and atomic wrappers](https://github.com/llvm/llvm-project/blob/0d261d1ca552c95a8f007e061c787ac7132fbcbc/clang/lib/Headers/__clang_cuda_device_functions.h) | `0d261d1ca552` |
| CUDA | [LLVM 23.1.3 CUDA warp, cache-hinted load and store, and funnel shift intrinsics](https://github.com/llvm/llvm-project/blob/0d261d1ca552c95a8f007e061c787ac7132fbcbc/clang/lib/Headers/__clang_cuda_intrinsics.h) | `0d261d1ca552` |
| GLSL | [GLSL 4.60 specification, chapter 8 (built-in functions)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/chapters/builtinfunctions.adoc) | `0099bf83b028` |
| GLSL | [GL_EXT_shader_quad_control (quad votes)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/ext/GLSL_EXT_shader_quad_control.txt) | `0099bf83b028` |
| GLSL | [GL_KHR_shader_subgroup (section 8.18, shader invocation group functions)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/khr/GL_KHR_shader_subgroup.txt) | `0099bf83b028` |
| GLSL | [GL_NV_shader_subgroup_partitioned (partitioned subgroup operations)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/nv/GL_NV_shader_subgroup_partitioned.txt) | `0099bf83b028` |
| GLSL | [GL_KHR_shader_subgroup_rotate (subgroup rotations)](https://github.com/KhronosGroup/GLSL/blob/0099bf83b0288469917fc2e2972cb0a2b74d6711/extensions/khr/GL_KHR_shader_subgroup_rotate.txt) | `0099bf83b028` |
| HIP | [LLVM 17.0.6 device-side HIP math functions and intrinsics](https://github.com/llvm/llvm-project/blob/6009708b4367171ccdbf4b5905cb6a803753fe18/clang/lib/Headers/__clang_hip_math.h) | `6009708b4367` |
| HIP | [ROCm 5.7.1 HIP atomic functions](https://github.com/ROCm/clr/blob/1949b1621a802ffb1492616adbae6154bfbe64ef/hipamd/include/hip/amd_detail/amd_hip_atomic.h) | `1949b1621a80` |
| HIP | [ROCm 5.7.1 HIP device functions (integer intrinsics, conversions, barriers)](https://github.com/ROCm/clr/blob/1949b1621a802ffb1492616adbae6154bfbe64ef/hipamd/include/hip/amd_detail/amd_device_functions.h) | `1949b1621a80` |
| HIP | [ROCm 5.7.1 HIP warp shuffles and lane permutes](https://github.com/ROCm/clr/blob/1949b1621a802ffb1492616adbae6154bfbe64ef/hipamd/include/hip/amd_detail/amd_warp_functions.h) | `1949b1621a80` |
| HLSL | [DXC v1.9.2602.24 intrinsic table](https://github.com/microsoft/DirectXShaderCompiler/blob/d355aa8364d34df3f0822ba0de8d1dfc75ae6f48/utils/hct/gen_intrin_main.txt) | `d355aa8364d3` |
| HLSL | [DXC v1.10.2605.37 (Shader Model 6.10 preview) intrinsic table](https://github.com/microsoft/DirectXShaderCompiler/blob/c4d8f4f99aa221da58cd540bf2099a2889632ab6/utils/hct/gen_intrin_main.txt) | `c4d8f4f99aa2` |
| Metal | [Metal Shading Language 4.1 standard library, from Apple metal version 32023.918 (metalfe-32023.918.1)](https://github.com/CrossGL/crosstl/blob/2bd604137d0b73f2913444393955b44836447632/tools/coverage/features/metal.txt) | this repository |
| Mojo | [Mojo 1.2.0 std.atomic functions and Atomic methods](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/atomic/atomic.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 std.atomic public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/atomic/__init__.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 std.bit functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/bit/bit.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 std.bit public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/bit/__init__.mojo) | `527d069ee11a` |
| Mojo | [MAX 26.7.0 max.gpu.primitives.block functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/primitives/block.mojo) | `527d069ee11a` |
| Mojo | [MAX 26.7.0 max.gpu.primitives.id functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/primitives/id.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 GPU index functions max.gpu re-exports](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/_gpu/primitives/id.mojo) | `527d069ee11a` |
| Mojo | [MAX 26.7.0 max.gpu synchronization functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/sync/sync.mojo) | `527d069ee11a` |
| Mojo | [MAX 26.7.0 max.gpu.sync public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/sync/__init__.mojo) | `527d069ee11a` |
| Mojo | [MAX 26.7.0 max.gpu.primitives.warp functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/primitives/warp.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 std.math functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/math/math.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 std.math public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/math/__init__.mojo) | `527d069ee11a` |
| Mojo | [Mojo 1.2.0 floating-point predicates std.math re-exports](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/utils/numerics.mojo) | `527d069ee11a` |
| OpenCL C | [LLVM 18.1.3 OpenCL C built-in function declarations](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c.h) | `c13b7485b879` |
| OpenCL C | [LLVM 18.1.3 OpenCL C as_type operators and printf](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c-base.h) | `c13b7485b879` |
| OpenCL C | [LLVM 18.1.3 OpenCL C pipe, enqueue and address-space built-ins](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/Builtins.def) | `c13b7485b879` |
| OpenCL C | [LLVM 18.1.3 OpenCL C keyword operators](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/TokenKinds.def) | `c13b7485b879` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module atomics](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/atomics.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module barrier](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/barrier.rs) | `62401280ab4b` |
| Rust | [glam 0.34.1 BVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/bool/bvec2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 BVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/bool/bvec3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 BVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/bool/bvec4.rs) | `f5c5a6b635c5` |
| Rust | [rust-gpu 0.11.0 spirv_std::ByteAddressableBuffer methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/byte_addressable_buffer.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module demote_to_helper_invocation_ext](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/demote_to_helper_invocation_ext.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module derivative](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/derivative.rs) | `62401280ab4b` |
| Rust | [glam 0.34.1 DMat2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dmat2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 DMat3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dmat3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 DMat4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dmat4.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 DQuat](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dquat.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 DVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dvec2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 DVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dvec3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 DVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dvec4.rs) | `f5c5a6b635c5` |
| Rust | [num-traits 0.2.19 Float trait](https://github.com/rust-num/num-traits/blob/7ec3d41d39b28190ec1d42db38021107b3951f3a/src/float.rs) | `7ec3d41d39b2` |
| Rust | [rust-gpu 0.11.0 spirv_std::image Image and SampledImage methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/image.rs) | `62401280ab4b` |
| Rust | [glam 0.34.1 IVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/i32/ivec2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 IVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/i32/ivec3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 IVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/i32/ivec4.rs) | `f5c5a6b635c5` |
| Rust | [rust-gpu 0.11.0 spirv_std debug_printf macros](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/macros/src/lib.rs) | `62401280ab4b` |
| Rust | [glam 0.34.1 Mat2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/mat2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Mat3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/mat3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Mat3A](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/mat3a.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Mat4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/mat4.rs) | `f5c5a6b635c5` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module mesh_shading](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/mesh_shading.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::float packing functions](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/float.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module primitive](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/primitive.rs) | `62401280ab4b` |
| Rust | [glam 0.34.1 Quat](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/quat.rs) | `f5c5a6b635c5` |
| Rust | [rust-gpu 0.11.0 spirv_std::ray_tracing RayQuery and AccelerationStructure methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/ray_tracing.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module ray_tracing](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/ray_tracing.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::RuntimeArray methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/runtime_array.rs) | `62401280ab4b` |
| Rust | [rust-gpu 0.11.0 spirv_std::arch, module subgroup](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/subgroup.rs) | `62401280ab4b` |
| Rust | [glam 0.34.1 UVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/u32/uvec2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 UVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/u32/uvec3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 UVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/u32/uvec4.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Vec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/vec2.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Vec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/vec3.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Vec3A](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/vec3a.rs) | `f5c5a6b635c5` |
| Rust | [glam 0.34.1 Vec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/vec4.rs) | `f5c5a6b635c5` |
| Slang | [Slang v2026.20 core module: HLSL-compatible built-in functions](https://github.com/shader-slang/slang/blob/d9ede2dd5836afc0e9586da18d9236b171d0faa8/source/slang/hlsl.meta.slang) | `d9ede2dd5836` |
| Slang | [Slang v2026.20 core module: core built-in functions](https://github.com/shader-slang/slang/blob/d9ede2dd5836afc0e9586da18d9236b171d0faa8/source/slang/core.meta.slang) | `d9ede2dd5836` |
| SPIR-V | [SPIR-V GLSL.std.450 extended instruction grammar](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/extinst.glsl.std.450.grammar.json) | `496543121ce6` |
| SPIR-V | [SPIR-V core grammar (execution models, capabilities, storage classes, instructions)](https://github.com/KhronosGroup/SPIRV-Headers/blob/496543121ce6419f23d6fa5d7194ba66c36212d2/include/spirv/unified1/spirv.core.grammar.json) | `496543121ce6` |
| WebGL | [ANGLE's GLSL ES built-in function table](https://github.com/google/angle/blob/1ff891807e391d842c33d552ea26ab26b5341ef4/src/compiler/translator/builtin_function_declarations.txt) | `1ff891807e39` |
| WGSL | [Tint's WGSL built-in function definitions](https://github.com/google/dawn/blob/ff7c6960f62d4249f967a78448918eec21705a86/src/tint/lang/wgsl/wgsl.def) | `ff7c6960f62d` |

Reference tools: clang Ubuntu clang version 18.1.3 (1ubuntu1), dxc libdxcompiler.so: 1.9(5191-d355aa83)(1.9.0.5191), dxc-preview libdxcompiler.so: 1.10(5373-c4d8f4f9)(1.10.0.5373), glslangValidator Glslang Version: 11:16.6.0, hipcc HIP version: 5.7.31921-0, metal Apple metal version 32023.921 (metalfe-32023.921.6), mojo Mojo 1.2.0 (2016d0cd), naga 30.0.1, nvcc nvcc: NVIDIA (R) Cuda compiler driver, rust-gpu rust-gpu 0.11.0 (rustc 1.99.0-nightly (d453bdd8f 2026-08-14)), slangc 2026.20, spirv-as SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9, spirv-dis SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9, spirv-val SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9, tint tint (npm webgpu 0.6.2).

## Gaps

Each row's wrong and refused features are grouped by diagnostic. A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`. Untested features are grouped by the reason no probe could measure them.

### GLSL ES output

<details>
<summary>7 untested: graphics 5, type 2</summary>

- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_EXT_clip_cull_distance` (2): `clip-distance`, `cull-distance`
- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`
- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_OES_viewport_array`: `viewport-index`

</details>

<details>
<summary>112 supported compute probes a runtime did not run</summary>

- `on opengles-llvmpipe, its native probe is rejected by the OpenGL driver` (99): `array-of-textures-nonuniform-index`, `barycentric-coordinate`, `control-attribute`, `half`, `int16`, `int8`, `integer-promotion`, `num-subgroups`, `num-subgroups-in-helper`, `shading-rate`, `subgroup-id`, `subgroup-id-in-helper`, `subgroup-invocation-id`, `subgroup-invocation-id-in-helper`, `subgroup-size`, `subgroup-size-in-helper`, `subgroupAdd`, `subgroupAll`, `subgroupAllEqual`, `subgroupAnd`, `subgroupAny`, `subgroupBallot`, `subgroupBallotBitCount`, `subgroupBallotBitExtract`, `subgroupBallotExclusiveBitCount`, `subgroupBallotFindLSB`, `subgroupBallotFindMSB`, `subgroupBallotInclusiveBitCount`, `subgroupBarrier`, `subgroupBroadcast`, `subgroupBroadcastFirst`, `subgroupClusteredAdd`, `subgroupClusteredAnd`, `subgroupClusteredMax`, `subgroupClusteredMin`, `subgroupClusteredMul`, `subgroupClusteredOr`, `subgroupClusteredRotate`, `subgroupClusteredXor`, `subgroupElect`, `subgroupExclusiveAdd`, `subgroupExclusiveAnd`, `subgroupExclusiveMax`, `subgroupExclusiveMin`, `subgroupExclusiveMul`, `subgroupExclusiveOr`, `subgroupExclusiveXor`, `subgroupInclusiveAdd`, `subgroupInclusiveAnd`, `subgroupInclusiveMax`, `subgroupInclusiveMin`, `subgroupInclusiveMul`, `subgroupInclusiveOr`, `subgroupInclusiveXor`, `subgroupInverseBallot`, `subgroupMax`, `subgroupMemoryBarrier`, `subgroupMemoryBarrierBuffer`, `subgroupMemoryBarrierImage`, `subgroupMemoryBarrierShared`, `subgroupMin`, `subgroupMul`, `subgroupOr`, `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`, `subgroupQuadAll`, `subgroupQuadAny`, `subgroupQuadBroadcast`, `subgroupQuadSwapDiagonal`, `subgroupQuadSwapHorizontal`, `subgroupQuadSwapVertical`, `subgroupRotate`, `subgroupShuffle`, `subgroupShuffleDown`, `subgroupShuffleUp`, `subgroupShuffleXor`, `subgroupXor`, `uint16`, `uint8`
- `it is GLSL for Vulkan, which OpenGL does not compile` (13): `descriptor-set`, `push-constant`, `push-constant-offset`, `shared-sampler`, `specialization-array-size`, `specialization-constant`, `specialization-constant-bool`, `specialization-constant-expression`, `specialization-constant-float`, `specialization-constant-in-helper`, `specialization-constant-vector`, `specialization-workgroup-size`, `subpassLoad`

</details>

### GLSL ES input

<details>
<summary>7 untested: graphics 5, type 2</summary>

- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_EXT_clip_cull_distance` (2): `clip-distance`, `cull-distance`
- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`
- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_OES_viewport_array`: `viewport-index`

</details>

<details>
<summary>112 supported compute probes a runtime did not run</summary>

- `on opengles-llvmpipe, its native probe is rejected by the OpenGL driver` (99): `array-of-textures-nonuniform-index`, `barycentric-coordinate`, `control-attribute`, `half`, `int16`, `int8`, `integer-promotion`, `num-subgroups`, `num-subgroups-in-helper`, `shading-rate`, `subgroup-id`, `subgroup-id-in-helper`, `subgroup-invocation-id`, `subgroup-invocation-id-in-helper`, `subgroup-size`, `subgroup-size-in-helper`, `subgroupAdd`, `subgroupAll`, `subgroupAllEqual`, `subgroupAnd`, `subgroupAny`, `subgroupBallot`, `subgroupBallotBitCount`, `subgroupBallotBitExtract`, `subgroupBallotExclusiveBitCount`, `subgroupBallotFindLSB`, `subgroupBallotFindMSB`, `subgroupBallotInclusiveBitCount`, `subgroupBarrier`, `subgroupBroadcast`, `subgroupBroadcastFirst`, `subgroupClusteredAdd`, `subgroupClusteredAnd`, `subgroupClusteredMax`, `subgroupClusteredMin`, `subgroupClusteredMul`, `subgroupClusteredOr`, `subgroupClusteredRotate`, `subgroupClusteredXor`, `subgroupElect`, `subgroupExclusiveAdd`, `subgroupExclusiveAnd`, `subgroupExclusiveMax`, `subgroupExclusiveMin`, `subgroupExclusiveMul`, `subgroupExclusiveOr`, `subgroupExclusiveXor`, `subgroupInclusiveAdd`, `subgroupInclusiveAnd`, `subgroupInclusiveMax`, `subgroupInclusiveMin`, `subgroupInclusiveMul`, `subgroupInclusiveOr`, `subgroupInclusiveXor`, `subgroupInverseBallot`, `subgroupMax`, `subgroupMemoryBarrier`, `subgroupMemoryBarrierBuffer`, `subgroupMemoryBarrierImage`, `subgroupMemoryBarrierShared`, `subgroupMin`, `subgroupMul`, `subgroupOr`, `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`, `subgroupQuadAll`, `subgroupQuadAny`, `subgroupQuadBroadcast`, `subgroupQuadSwapDiagonal`, `subgroupQuadSwapHorizontal`, `subgroupQuadSwapVertical`, `subgroupRotate`, `subgroupShuffle`, `subgroupShuffleDown`, `subgroupShuffleUp`, `subgroupShuffleXor`, `subgroupXor`, `uint16`, `uint8`
- `it is GLSL for Vulkan, which OpenGL does not compile` (13): `descriptor-set`, `push-constant`, `push-constant-offset`, `shared-sampler`, `specialization-array-size`, `specialization-constant`, `specialization-constant-bool`, `specialization-constant-expression`, `specialization-constant-float`, `specialization-constant-in-helper`, `specialization-constant-vector`, `specialization-workgroup-size`, `subpassLoad`

</details>

### GLSL output

<details>
<summary>54 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (22): `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`
- `llvmpipe's OpenGL has no mesh stage` (11): `mesh`, `mesh-cull-primitive`, `mesh-layer`, `mesh-local-invocation-index`, `mesh-output-lines`, `mesh-output-points`, `mesh-per-primitive-output`, `mesh-primitive-id`, `mesh-task-payload`, `mesh-viewport-index`, `mesh-workgroup-id`
- `llvmpipe's OpenGL has no task stage` (4): `task`, `task-local-invocation-index`, `task-payload-array`, `task-workgroup-id`
- `on opengl-llvmpipe, its native probe is rejected by the OpenGL driver` (4): `barycentric-coordinate`, `rasterizer-ordered-buffer`, `rasterizer-ordered-image`, `shading-rate`
- `llvmpipe's OpenGL has no ray-generation stage` (3): `ray-callable-data`, `ray-generation`, `ray-payload`
- `llvmpipe's OpenGL has no closest-hit stage` (2): `closest-hit`, `ray-custom-attributes`
- `llvmpipe's OpenGL has no intersection stage` (2): `intersection`, `ray-reported-attributes`
- `llvmpipe's OpenGL has no miss stage` (2): `miss`, `ray-shader-record`
- `it is GLSL for Vulkan, which OpenGL does not compile`: `subpassLoad`
- `llvmpipe's OpenGL has no any-hit stage`: `any-hit`
- `llvmpipe's OpenGL has no callable stage`: `callable`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`

</details>

### GLSL input

<details>
<summary>54 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (22): `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`
- `llvmpipe's OpenGL has no mesh stage` (11): `mesh`, `mesh-cull-primitive`, `mesh-layer`, `mesh-local-invocation-index`, `mesh-output-lines`, `mesh-output-points`, `mesh-per-primitive-output`, `mesh-primitive-id`, `mesh-task-payload`, `mesh-viewport-index`, `mesh-workgroup-id`
- `llvmpipe's OpenGL has no task stage` (4): `task`, `task-local-invocation-index`, `task-payload-array`, `task-workgroup-id`
- `on opengl-llvmpipe, its native probe is rejected by the OpenGL driver` (4): `barycentric-coordinate`, `rasterizer-ordered-buffer`, `rasterizer-ordered-image`, `shading-rate`
- `llvmpipe's OpenGL has no ray-generation stage` (3): `ray-callable-data`, `ray-generation`, `ray-payload`
- `llvmpipe's OpenGL has no closest-hit stage` (2): `closest-hit`, `ray-custom-attributes`
- `llvmpipe's OpenGL has no intersection stage` (2): `intersection`, `ray-reported-attributes`
- `llvmpipe's OpenGL has no miss stage` (2): `miss`, `ray-shader-record`
- `it is GLSL for Vulkan, which OpenGL does not compile`: `subpassLoad`
- `llvmpipe's OpenGL has no any-hit stage`: `any-hit`
- `llvmpipe's OpenGL has no callable stage`: `callable`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`

</details>

### HLSL output

<details>
<summary>146 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, dxc writes no SPIR-V for it` (51): `AddUint64`, `Barrier`, `DebugBreak`, `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`, `GetGroupWaveCount`, `GetGroupWaveIndex`, `InterlockedCompareExchangeFloatBitwise`, `InterlockedCompareStoreFloatBitwise`, `IsHelperLane`, `QuadReadLaneAt`, `RWByteAddressBuffer.InterlockedAdd64`, `RWByteAddressBuffer.InterlockedAnd64`, `RWByteAddressBuffer.InterlockedCompareExchange64`, `RWByteAddressBuffer.InterlockedCompareExchangeFloatBitwise`, `RWByteAddressBuffer.InterlockedCompareStore64`, `RWByteAddressBuffer.InterlockedCompareStoreFloatBitwise`, `RWByteAddressBuffer.InterlockedExchange64`, `RWByteAddressBuffer.InterlockedExchangeFloat`, `RWByteAddressBuffer.InterlockedMax64`, `RWByteAddressBuffer.InterlockedMin64`, `RWByteAddressBuffer.InterlockedOr64`, `RWByteAddressBuffer.InterlockedXor64`, `RWTexture2DMS.GetDimensions`, `RWTexture2DMS.GetSamplePosition`, `RWTexture2DMS.Load`, `RWTexture2DMSArray.GetDimensions`, `RWTexture2DMSArray.GetSamplePosition`, `RWTexture2DMSArray.Load`, `RayQuery.CandidateClusterID`, `RayQuery.CandidateTriangleObjectPositions`, `RayQuery.CommittedClusterID`, `RayQuery.CommittedTriangleObjectPositions`, `Texture2D.GatherCmpAlpha`, `Texture2D.GatherCmpBlue`, `Texture2D.GatherCmpGreen`, `Texture2D.GatherRaw`, `Texture2DArray.GatherCmpAlpha`, `Texture2DArray.GatherCmpBlue`, `Texture2DArray.GatherCmpGreen`, `Texture2DArray.GatherRaw`, `TextureCUBE.GatherCmpAlpha`, `TextureCUBE.GatherCmpBlue`, `TextureCUBE.GatherCmpGreen`, `TextureCUBEArray.GatherCmpAlpha`, `TextureCUBEArray.GatherCmpBlue`, `TextureCUBEArray.GatherCmpGreen`, `WaveMultiPrefixCountBits`, `dx::IsDebuggerPresent`
- `on d3d12-warp, it reads a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, its native probe did not run (harness-error)` (33): `AppendStructuredBuffer.Append`, `AppendStructuredBuffer.GetDimensions`, `ByteAddressBuffer.GetDimensions`, `ByteAddressBuffer.Load`, `ByteAddressBuffer.Load2`, `ByteAddressBuffer.Load3`, `ByteAddressBuffer.Load4`, `ConsumeStructuredBuffer.Consume`, `ConsumeStructuredBuffer.GetDimensions`, `RWByteAddressBuffer.GetDimensions`, `RWByteAddressBuffer.InterlockedAdd`, `RWByteAddressBuffer.InterlockedAnd`, `RWByteAddressBuffer.InterlockedCompareExchange`, `RWByteAddressBuffer.InterlockedCompareStore`, `RWByteAddressBuffer.InterlockedExchange`, `RWByteAddressBuffer.InterlockedMax`, `RWByteAddressBuffer.InterlockedMin`, `RWByteAddressBuffer.InterlockedOr`, `RWByteAddressBuffer.InterlockedXor`, `RWByteAddressBuffer.Load`, `RWByteAddressBuffer.Load2`, `RWByteAddressBuffer.Load3`, `RWByteAddressBuffer.Load4`, `RWByteAddressBuffer.Store`, `RWByteAddressBuffer.Store2`, `RWByteAddressBuffer.Store3`, `RWByteAddressBuffer.Store4`, `RWStructuredBuffer.DecrementCounter`, `RWStructuredBuffer.GetDimensions`, `RWStructuredBuffer.IncrementCounter`, `RWStructuredBuffer.Load`, `StructuredBuffer.GetDimensions`, `StructuredBuffer.Load`
- `on d3d12-warp, its native probe did not run (harness-error)` (28): `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`, `RWByteAddressBuffer.InterlockedCompareExchange`, `RWByteAddressBuffer.InterlockedCompareExchange64`, `RWByteAddressBuffer.InterlockedCompareExchangeFloatBitwise`, `RWByteAddressBuffer.InterlockedExchange`, `RWByteAddressBuffer.InterlockedExchange64`, `RWByteAddressBuffer.InterlockedExchangeFloat`, `RWStructuredBuffer.DecrementCounter`, `RWStructuredBuffer.IncrementCounter`, `RWTexture2DMS.GetDimensions`, `RWTexture2DMS.GetSamplePosition`, `RWTexture2DMS.Load`, `RWTexture2DMSArray.GetDimensions`, `RWTexture2DMSArray.GetSamplePosition`, `RWTexture2DMSArray.Load`, `Texture2DArrayMS.GetDimensions`, `Texture2DArrayMS.GetSamplePosition`, `Texture2DArrayMS.Load`, `Texture2DMS.GetDimensions`, `Texture2DMS.GetSamplePosition`, `Texture2DMS.Load`, `descriptor-set`, `push-constant`, `push-constant-offset`, `unsized-array-of-textures`
- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (6): `WaveMatch`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (5): `asfloat16`, `asint16`, `asuint16`, `dot2add`, `half`
- `on d3d12-warp, its native probe did not run (invalid)` (3): `asfloat16`, `dot2add`, `printf`

</details>

### HLSL input

<details>
<summary>146 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, dxc writes no SPIR-V for it` (51): `AddUint64`, `Barrier`, `DebugBreak`, `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`, `GetGroupWaveCount`, `GetGroupWaveIndex`, `InterlockedCompareExchangeFloatBitwise`, `InterlockedCompareStoreFloatBitwise`, `IsHelperLane`, `QuadReadLaneAt`, `RWByteAddressBuffer.InterlockedAdd64`, `RWByteAddressBuffer.InterlockedAnd64`, `RWByteAddressBuffer.InterlockedCompareExchange64`, `RWByteAddressBuffer.InterlockedCompareExchangeFloatBitwise`, `RWByteAddressBuffer.InterlockedCompareStore64`, `RWByteAddressBuffer.InterlockedCompareStoreFloatBitwise`, `RWByteAddressBuffer.InterlockedExchange64`, `RWByteAddressBuffer.InterlockedExchangeFloat`, `RWByteAddressBuffer.InterlockedMax64`, `RWByteAddressBuffer.InterlockedMin64`, `RWByteAddressBuffer.InterlockedOr64`, `RWByteAddressBuffer.InterlockedXor64`, `RWTexture2DMS.GetDimensions`, `RWTexture2DMS.GetSamplePosition`, `RWTexture2DMS.Load`, `RWTexture2DMSArray.GetDimensions`, `RWTexture2DMSArray.GetSamplePosition`, `RWTexture2DMSArray.Load`, `RayQuery.CandidateClusterID`, `RayQuery.CandidateTriangleObjectPositions`, `RayQuery.CommittedClusterID`, `RayQuery.CommittedTriangleObjectPositions`, `Texture2D.GatherCmpAlpha`, `Texture2D.GatherCmpBlue`, `Texture2D.GatherCmpGreen`, `Texture2D.GatherRaw`, `Texture2DArray.GatherCmpAlpha`, `Texture2DArray.GatherCmpBlue`, `Texture2DArray.GatherCmpGreen`, `Texture2DArray.GatherRaw`, `TextureCUBE.GatherCmpAlpha`, `TextureCUBE.GatherCmpBlue`, `TextureCUBE.GatherCmpGreen`, `TextureCUBEArray.GatherCmpAlpha`, `TextureCUBEArray.GatherCmpBlue`, `TextureCUBEArray.GatherCmpGreen`, `WaveMultiPrefixCountBits`, `dx::IsDebuggerPresent`
- `on d3d12-warp, it reads a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, its native probe did not run (harness-error)` (33): `AppendStructuredBuffer.Append`, `AppendStructuredBuffer.GetDimensions`, `ByteAddressBuffer.GetDimensions`, `ByteAddressBuffer.Load`, `ByteAddressBuffer.Load2`, `ByteAddressBuffer.Load3`, `ByteAddressBuffer.Load4`, `ConsumeStructuredBuffer.Consume`, `ConsumeStructuredBuffer.GetDimensions`, `RWByteAddressBuffer.GetDimensions`, `RWByteAddressBuffer.InterlockedAdd`, `RWByteAddressBuffer.InterlockedAnd`, `RWByteAddressBuffer.InterlockedCompareExchange`, `RWByteAddressBuffer.InterlockedCompareStore`, `RWByteAddressBuffer.InterlockedExchange`, `RWByteAddressBuffer.InterlockedMax`, `RWByteAddressBuffer.InterlockedMin`, `RWByteAddressBuffer.InterlockedOr`, `RWByteAddressBuffer.InterlockedXor`, `RWByteAddressBuffer.Load`, `RWByteAddressBuffer.Load2`, `RWByteAddressBuffer.Load3`, `RWByteAddressBuffer.Load4`, `RWByteAddressBuffer.Store`, `RWByteAddressBuffer.Store2`, `RWByteAddressBuffer.Store3`, `RWByteAddressBuffer.Store4`, `RWStructuredBuffer.DecrementCounter`, `RWStructuredBuffer.GetDimensions`, `RWStructuredBuffer.IncrementCounter`, `RWStructuredBuffer.Load`, `StructuredBuffer.GetDimensions`, `StructuredBuffer.Load`
- `on d3d12-warp, its native probe did not run (harness-error)` (28): `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`, `RWByteAddressBuffer.InterlockedCompareExchange`, `RWByteAddressBuffer.InterlockedCompareExchange64`, `RWByteAddressBuffer.InterlockedCompareExchangeFloatBitwise`, `RWByteAddressBuffer.InterlockedExchange`, `RWByteAddressBuffer.InterlockedExchange64`, `RWByteAddressBuffer.InterlockedExchangeFloat`, `RWStructuredBuffer.DecrementCounter`, `RWStructuredBuffer.IncrementCounter`, `RWTexture2DMS.GetDimensions`, `RWTexture2DMS.GetSamplePosition`, `RWTexture2DMS.Load`, `RWTexture2DMSArray.GetDimensions`, `RWTexture2DMSArray.GetSamplePosition`, `RWTexture2DMSArray.Load`, `Texture2DArrayMS.GetDimensions`, `Texture2DArrayMS.GetSamplePosition`, `Texture2DArrayMS.Load`, `Texture2DMS.GetDimensions`, `Texture2DMS.GetSamplePosition`, `Texture2DMS.Load`, `descriptor-set`, `push-constant`, `push-constant-offset`, `unsized-array-of-textures`
- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (6): `WaveMatch`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (5): `asfloat16`, `asint16`, `asuint16`, `dot2add`, `half`
- `on d3d12-warp, its native probe did not run (invalid)` (3): `asfloat16`, `dot2add`, `printf`

</details>

### Metal output

<details>
<summary>6 supported compute probes a runtime did not run</summary>

- `on metal-apple, its native probe did not run (driver-rejected)` (6): `atomic_max`, `atomic_max_explicit`, `atomic_min`, `atomic_min_explicit`, `deinterleave`, `interleave`

</details>

### Metal input

<details>
<summary>6 supported compute probes a runtime did not run</summary>

- `on metal-apple, its native probe did not run (driver-rejected)` (6): `atomic_max`, `atomic_max_explicit`, `atomic_min`, `atomic_min_explicit`, `deinterleave`, `interleave`

</details>

### Mojo output

<details>
<summary>23 gaps: 23 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target mojo) [project.translate.undeclared-function]` (17): `async_copy_arrive`, `cp_async_bulk_commit_group`, `cp_async_bulk_wait_group`, `mbarrier_arrive`, `mbarrier_arrive_expect_tx_relaxed`, `mbarrier_arrive_expect_tx_shared`, `mbarrier_init`, `mbarrier_test_wait`, `mbarrier_try_wait_parity_shared`, `named_barrier`, `named_barrier_arrive`, `s_waitcnt`, `s_waitcnt_barrier`, `scalb`, `schedule_barrier`, `umma_arrive_leader_cta`, `umma_arrive_peer_cta`
- `CrossGL has no spelling for this operation: no CrossGL warp reduction applies a function the kernel passes` (2): `warp.lane_group_reduce`, `warp.reduce`
- `CrossGL has no AMD instruction scheduling groups`: `schedule_group_barrier`
- `CrossGL has no spelling for this operation: CrossGL's compare-and-swap returns the value it found, and compare_exchange returns whether it stored and writes the value it found to its expected argument`: `Atomic.compare_exchange`
- `CrossGL has no spelling for this operation: CrossGL's lane match over the whole warp is CUDA's __match_all_sync, which also returns whether the lanes agree through a pointer`: `warp.match_all`
- `CrossGL has no spelling for this operation: no CrossGL function returns a quotient and a remainder together`: `divmod`

</details>

### Mojo input

<details>
<summary>19 gaps: 19 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call '<feature>(...)' has no CrossGL form in the importer: it drives a hardware barrier of NVIDIA GPUs that CrossGL does not have (target cgl) [project.translate.mojo-import-unsupported]` (12): `async_copy_arrive`, `cp_async_bulk_commit_group`, `cp_async_bulk_wait_group`, `mbarrier_arrive`, `mbarrier_arrive_expect_tx_relaxed`, `mbarrier_arrive_expect_tx_shared`, `mbarrier_init`, `mbarrier_test_wait`, `mbarrier_try_wait_parity_shared`, `named_barrier_arrive`, `umma_arrive_leader_cta`, `umma_arrive_peer_cta`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call 'sm_id(...)' has no CrossGL form in the importer: CrossGL does not say which processor a block runs on (target cgl) [project.translate.mojo-import-unsupported]`: `sm_id`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call 'scalb(...)' has no CrossGL form in the importer: CrossGL scales by an integer exponent only (target cgl) [project.translate.mojo-import-unsupported]`: `scalb`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call 'named_barrier(...)' has no CrossGL form in the importer: it waits for a given number of the block's threads, and a CrossGL barrier waits for all of them (target cgl) [project.translate.mojo-import-unsupported]`: `named_barrier`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'spread4(x).shuffle[N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `call-result-access`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'table[(N - k)].shuffle[N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `constant-vector-array`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'v.shuffle[N, N, N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `swizzle`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo constructs: the parameterized Mojo call '(v * N.N).shuffle[N, N](...)' has no CrossGL form in the importer; the parameterized Mojo call 'v.shuffle[N, N, N, N](...)' has no CrossGL form in the importer; the parameterized Mojo call '(v + N).shuffle[N, N](...)' has no Cr`: `expression-swizzle`

</details>

### OpenCL C input

<details>
<summary>39 gaps: 39 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.undeclared-type: UndeclaredTypeError: type 'reserve_id_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (13): `commit_read_pipe`, `commit_write_pipe`, `is_valid_reserve_id`, `reserve_read_pipe`, `reserve_write_pipe`, `sub_group_commit_read_pipe`, `sub_group_commit_write_pipe`, `sub_group_reserve_read_pipe`, `sub_group_reserve_write_pipe`, `work_group_commit_read_pipe`, `work_group_commit_write_pipe`, `work_group_reserve_read_pipe`, `work_group_reserve_write_pipe`
- `project.translate.opencl-block-unsupported: OpenCLBlockUnsupportedError: OpenCL block literals have no CrossGL equivalent: CrossGL has no closures or function values [project.translate.opencl-block-unsupported]` (5): `enqueue_kernel`, `get_kernel_max_sub_group_size_for_ndrange`, `get_kernel_preferred_work_group_size_multiple`, `get_kernel_sub_group_count_for_ndrange`, `get_kernel_work_group_size`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event, <feature>` (4): `is_valid_event`, `release_event`, `retain_event`, `set_user_event_status`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'pipe_i32' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (4): `get_pipe_max_packets`, `get_pipe_num_packets`, `read_pipe`, `write_pipe`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'ndrange_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (3): `ndrange_1D`, `ndrange_2D`, `ndrange_3D`
- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: <feature>: the channel format of an image is host state that no shading language reads [project.translate.opencl-image-read-unsupported]` (2): `get_image_channel_data_type`, `get_image_channel_order`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event`: `create_user_event`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: capture_event_profiling_info, create_user_event`: `capture_event_profiling_info`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event`: `enqueue_marker`
- `project.translate.directx-device-variable-unsupported: DeviceVariableUnsupportedError: device variable 'acc' is one object shared by every invocation, and directx output has no program-scope device memory to hold it; bind it as a buffer instead (target directx) [project.translate.directx-device-variable-unsupported]`: `device-global`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: resource '<probe>' is volatile: HLSL has no volatile resource qualifier (DXC rejects 'volatile' on a global), and globallycoherent does not keep the compiler from merging or removing repeated accesses (target directx) [project.translate.directx-lowering-unsupported]`: `volatile-buffer`
- `project.translate.opencl-printf-value-unsupported: OpenCLPrintfValueUnsupportedError: OpenCL C printf returns an int (N, or -N on failure), and CrossGL printf, the Vulkan debug print, returns nothing, so its result cannot be read [project.translate.opencl-printf-value-unsupported]`: `printf`
- `project.translate.opencl-work-item-unsupported: OpenCLWorkItemUnsupportedError: OpenCL C get_work_dim() returns the number of dimensions the host passes to clEnqueueNDRangeKernel, which no CrossGL target exposes to a kernel [project.translate.opencl-work-item-unsupported]`: `get_work_dim`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'queue_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]`: `get_default_queue`

</details>

### Rust output

<details>
<summary>37 gaps: 37 refused, 0 wrong</summary>

Refused, by diagnostic:

- `CrossGL has no spelling for this operation: no CrossGL function returns an optional value` (8): `IVec3::checked_add`, `IVec3::checked_add_unsigned`, `IVec3::checked_div`, `IVec3::checked_manhattan_distance`, `IVec3::checked_sub`, `IVec3::checked_sub_unsigned`, `UVec3::checked_add_signed`, `Vec3::try_normalize`
- `CrossGL has no spelling for this operation: no CrossGL built-in computes it` (6): `Mat4::from_euler`, `Mat4::to_euler`, `Mat4::to_scale_rotation_translation`, `Quat::from_euler`, `Quat::to_axis_angle`, `Quat::to_euler`
- `CrossGL has no spelling for this operation: CrossGL declares a byte-address buffer as a resource, and makes none from a storage buffer or from another` (3): `ByteAddressableBuffer::as_ref`, `ByteAddressableBuffer::from_mut_slice`, `ByteAddressableBuffer::from_slice`
- `CrossGL has no spelling for this operation: no CrossGL function converts a matrix to an array` (3): `Mat4::to_cols_array`, `Mat4::to_cols_array_2d`, `Mat4::to_rows_array`
- `CrossGL has no spelling for this operation: CrossGL declares an acceleration structure as a resource, and makes none from an address` (2): `AccelerationStructure::from_u64`, `AccelerationStructure::from_vec`
- `CrossGL has no spelling for this operation: no CrossGL function converts a vector to an array` (2): `Quat::to_array`, `Vec3::to_array`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: ray query: '<feature>' returns a 4x3 or 3x4 matrix, and glam has no non-square matrix type; only a column of an object-to-world matrix at a literal index is a value (target rust) [project.translate.rust-lowering-unsupported]` (2): `RayQuery::get_candidate_intersection_object_to_world`, `RayQuery::get_committed_intersection_object_to_world`
- `CrossGL has no spelling for this operation: CrossGL has no closures or function values`: `Vec3::map`
- `CrossGL has no spelling for this operation: CrossGL has no references to a matrix's columns`: `Mat4::col_mut`
- `CrossGL has no spelling for this operation: no CrossGL function changes a row of a matrix in place`: `Mat4::set_row`
- `CrossGL has no spelling for this operation: no CrossGL function changes an element of a vector in place`: `BVec3::set`
- `CrossGL has no spelling for this operation: no CrossGL function returns a float's category`: `Float::classify`
- `CrossGL has no spelling for this operation: no CrossGL function returns a float's mantissa, exponent and sign as integers`: `Float::integer_decode`
- `CrossGL has no spelling for this operation: no CrossGL function returns a vector's direction and length together`: `Vec3::normalize_and_length`
- `CrossGL has no spelling for this operation: no CrossGL function returns two vectors orthonormal to a vector`: `Vec3::any_orthonormal_pair`
- `project.translate.rust-shadow-sample-unsupported: ShadowSampleUnsupportedError: operation 'textureProj' on sampler2DShadow cannot be lowered to a depth comparison: CrossGL has no compare form with a level-of-detail bias for this target (HLSL SampleCmpBias needs Shader Model N.N, and WGSL has no biased comparison); sample with textureCompare, or with textureCompareLod at an expl`: `Image::sample_depth_reference_with_project_coordinate_with(bias)`
- `project.translate.rust-shadow-sample-unsupported: ShadowSampleUnsupportedError: operation 'texture' on sampler2DShadow cannot be lowered to a depth comparison: CrossGL has no compare form with a level-of-detail bias for this target (HLSL SampleCmpBias needs Shader Model N.N, and WGSL has no biased comparison); sample with textureCompare, or with textureCompareLod at an explicit`: `Image::sample_depth_reference_with(bias)`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'demote_to_helper_invocation' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target rust) [project.translate.undeclared-function]`: `demote_to_helper_invocation`

</details>

<details>
<summary>11 untested: function 11</summary>

- `the probe itself is rejected: error: cannot cast between pointer types` (4): `IVec3::chebyshev_distance`, `Mat4::write_cols_to_slice`, `Quat::write_to_slice`, `Vec3::write_to_slice`
- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

</details>

<details>
<summary>7 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (harness-error)` (4): `ByteAddressableBuffer::load`, `ByteAddressableBuffer::load_unchecked`, `ByteAddressableBuffer::store`, `ByteAddressableBuffer::store_unchecked`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`
- `on vulkan-lavapipe, its native probe did not run (invalid)`: `vector-dynamic-index`
- `on vulkan-lavapipe, the translation did not run (invalid)`: `texture-1d-array`

</details>

### Rust input

<details>
<summary>14 gaps: 13 refused, 1 wrong</summary>

Wrong, by cause ([open bug issues](https://github.com/CrossGL/crosstl/issues?q=is:issue%20is:open%20label:coverage%20label:bug%20label:backend:rust%20label:direction:input)):

- `on vulkan-lavapipe as SPIR-V from rust-gpu, the translation computes different results from the native probe`: `IVec3::saturating_div`

Refused, by diagnostic:

- `project.translate.rust-geometry-stream-unsupported: GeometryStreamUnsupportedError: geometry entry point parameter '<probe>' (no system value) is neither the input primitive, the output stream, SV_GSInstanceID nor SV_PrimitiveID; rust geometry shaders write vertices through stage outputs and EmitVertex() (target rust) [project.translate.rust-geometry-stream-unsupported]` (3): `emit_stream_vertex`, `end_primitive`, `end_stream_primitive`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: inline assembly 'asm!' is written for one instruction set, and CrossGL has no inline assembly (target cgl) [project.translate.rust-import-unsupported]` (2): `texel-buffer`, `texture-1d-array`
- `project.translate.rust-geometry-stream-unsupported: GeometryStreamUnsupportedError: geometry entry point parameter '<probe>' (no system value) is neither the input primitive, the output stream, SV_GSInstanceID nor SV_PrimitiveID; rust geometry shaders write vertices through stage outputs and EmitVertex() (target rust) [project.translate.rust-geometry-stream-unsupported]`: `emit_vertex`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: the macro 'spirv_std::debug_printf!' has no CrossGL translation: its expansion is not known to the importer (target cgl) [project.translate.rust-import-unsupported]`: `debug_printf!`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: the macro 'spirv_std::debug_printfln!' has no CrossGL translation: its expansion is not known to the importer (target cgl) [project.translate.rust-import-unsupported]`: `debug_printfln!`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'spirv_std::ray_tracing::AccelerationStructure::from_u64' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]`: `AccelerationStructure::from_u64`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'spirv_std::ray_tracing::AccelerationStructure::from_vec' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]`: `AccelerationStructure::from_vec`
- `project.translate.rust-refused: RustRefusal: Unsupported Rust texture member operation sample_depth_reference_with`: `Image::sample_depth_reference_with(bias)`
- `project.translate.rust-refused: RustRefusal: Unsupported Rust texture member operation sample_depth_reference_with_project_coordinate_with`: `Image::sample_depth_reference_with_project_coordinate_with(bias)`
- `project.translate.rust-tuple-field: TupleFieldUnsupportedError: tuple field access '.N' is not supported: no rust lowering exists for tuple values (target rust) [project.translate.rust-tuple-field]`: `Float::integer_decode`

</details>

<details>
<summary>11 untested: function 11</summary>

- `the probe itself is rejected: error: cannot cast between pointer types` (4): `IVec3::chebyshev_distance`, `Mat4::write_cols_to_slice`, `Quat::write_to_slice`, `Vec3::write_to_slice`
- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

</details>

<details>
<summary>12 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (harness-error)` (6): `ByteAddressableBuffer::load`, `ByteAddressableBuffer::load_unchecked`, `ByteAddressableBuffer::store`, `ByteAddressableBuffer::store_unchecked`, `RuntimeArray::index`, `RuntimeArray::index_mut`
- `on vulkan-lavapipe, its native probe did not run (invalid)` (4): `Mat4::col_mut`, `Mat4::to_euler`, `Quat::to_euler`, `vector-dynamic-index`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats`: `RayQuery::initialize`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`

</details>

### Slang output

<details>
<summary>15 gaps: 15 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]` (12): `InterlockedAddF16Emulated`, `InterlockedAddF16x2`, `defaultGetDescriptorFromHandle`, `getDescriptorFromDescriptorHeapEXT`, `getDescriptorFromDynamicResourceHeap`, `getDescriptorFromExplicitHeapIndex`, `getStringHash`, `loadAligned`, `makeTuple`, `nonuniform`, `storeAligned`, `usesNativeSpirvDescriptorHandle`
- `project.translate.slang-refused: SlangRefusal: Slang geometry stage must declare at most one stream output parameter`: `geometry-streams`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'Tuple' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]`: `concat`
- `project.translate.workgroup-uniform-load-unsupported: WorkgroupUniformLoadError: workgroupUniformLoad: '<probe>' is not a shared variable declared at program or stage scope for slang (target slang) [project.translate.workgroup-uniform-load-unsupported]`: `workgroupUniformLoad`

</details>

<details>
<summary>9 untested: function 9</summary>

- `needs the OptiX SDK headers, which the CUDA toolkit does not include` (8): `GetInstanceTraversable`, `GetTransformListHandle`, `GetTransformListSize`, `GetTraversableChild`, `GetTraversableInstanceId`, `GetTraversableObjectToWorld`, `GetTraversableTransformType`, `GetTraversableWorldToObject`
- `the probe itself is rejected: error: slangc exited with status -11 and no message`: `createDynamicObject`

</details>

<details>
<summary>63 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (31): `QuadAll`, `QuadAny`, `WaveMatch`, `WaveMultiBitAnd`, `WaveMultiBitOr`, `WaveMultiBitXor`, `WaveMultiMax`, `WaveMultiMin`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixExclusiveBitAnd`, `WaveMultiPrefixExclusiveBitOr`, `WaveMultiPrefixExclusiveBitXor`, `WaveMultiPrefixExclusiveMax`, `WaveMultiPrefixExclusiveMin`, `WaveMultiPrefixExclusiveProduct`, `WaveMultiPrefixExclusiveSum`, `WaveMultiPrefixInclusiveBitAnd`, `WaveMultiPrefixInclusiveBitOr`, `WaveMultiPrefixInclusiveBitXor`, `WaveMultiPrefixInclusiveMax`, `WaveMultiPrefixInclusiveMin`, `WaveMultiPrefixInclusiveProduct`, `WaveMultiPrefixInclusiveSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`, `WaveMultiProduct`, `WaveMultiSum`, `abort`, `coopVecLoadGroupshared`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (12): `asfloat16`, `copysign_half`, `dot2add`, `f16tof32`, `f32tof16`, `f32tof16_`, `half`, `unpackHalf2x16ToHalf`, `unpackSnorm2x16ToHalf`, `unpackSnorm4x8ToHalf`, `unpackUnorm2x16ToHalf`, `unpackUnorm4x8ToHalf`
- `on vulkan-lavapipe, its native probe did not run (harness-error)` (8): `coopVecLoad`, `coopVecLoadCoherent`, `coopVecMatMul`, `coopVecMatMulAdd`, `coopVecMatMulAddPacked`, `coopVecMatMulPacked`, `coopVecOuterProductAccumulate`, `coopVecReduceSumAccumulate`
- `on vulkan-lavapipe, slangc writes no SPIR-V for it` (6): `WaveMultiPrefixCountBits`, `cudaBlockDim`, `cudaBlockIdx`, `cudaThreadIdx`, `debugBreak`, `dst`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (4): `clock2x32ARB`, `clockARB`, `getRealtimeClock`, `getRealtimeClockLow`
- `on vulkan-lavapipe, its native probe did not run (invalid)` (2): `InterlockedCompareExchangeFloatBitwise`, `specialization-workgroup-size`

</details>

### Slang input

<details>
<summary>11 gaps: 11 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]` (5): `concat`, `defaultGetDescriptorFromHandle`, `getDescriptorFromDescriptorHeapEXT`, `getDescriptorFromDynamicResourceHeap`, `getDescriptorFromExplicitHeapIndex`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang <feature> has no CrossGL atomic operation (target cgl) [project.translate.slang-import-unsupported]` (2): `InterlockedAddF16Emulated`, `InterlockedAddF16x2`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang InterlockedCompareStoreFloatBitwise needs a float location (target cgl) [project.translate.slang-import-unsupported]`: `InterlockedCompareStoreFloatBitwise`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang's abort is ending the whole dispatch with a message, which CrossGL cannot express (target cgl) [project.translate.slang-import-unsupported]`: `abort`
- `project.translate.slang-refused: SlangRefusal: Slang geometry stage must declare at most one stream output parameter`: `geometry-streams`
- `project.translate.workgroup-uniform-load-unsupported: WorkgroupUniformLoadError: workgroupUniformLoad: '<probe>' is not a shared variable declared at program or stage scope for slang (target slang) [project.translate.workgroup-uniform-load-unsupported]`: `workgroupUniformLoad`

</details>

<details>
<summary>9 untested: function 9</summary>

- `needs the OptiX SDK headers, which the CUDA toolkit does not include` (8): `GetInstanceTraversable`, `GetTransformListHandle`, `GetTransformListSize`, `GetTraversableChild`, `GetTraversableInstanceId`, `GetTraversableObjectToWorld`, `GetTraversableTransformType`, `GetTraversableWorldToObject`
- `the probe itself is rejected: error: slangc exited with status -11 and no message`: `createDynamicObject`

</details>

<details>
<summary>65 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (30): `QuadAll`, `QuadAny`, `WaveMatch`, `WaveMultiBitAnd`, `WaveMultiBitOr`, `WaveMultiBitXor`, `WaveMultiMax`, `WaveMultiMin`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixExclusiveBitAnd`, `WaveMultiPrefixExclusiveBitOr`, `WaveMultiPrefixExclusiveBitXor`, `WaveMultiPrefixExclusiveMax`, `WaveMultiPrefixExclusiveMin`, `WaveMultiPrefixExclusiveProduct`, `WaveMultiPrefixExclusiveSum`, `WaveMultiPrefixInclusiveBitAnd`, `WaveMultiPrefixInclusiveBitOr`, `WaveMultiPrefixInclusiveBitXor`, `WaveMultiPrefixInclusiveMax`, `WaveMultiPrefixInclusiveMin`, `WaveMultiPrefixInclusiveProduct`, `WaveMultiPrefixInclusiveSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`, `WaveMultiProduct`, `WaveMultiSum`, `coopVecLoadGroupshared`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (12): `asfloat16`, `copysign_half`, `dot2add`, `f16tof32`, `f32tof16`, `f32tof16_`, `half`, `unpackHalf2x16ToHalf`, `unpackSnorm2x16ToHalf`, `unpackSnorm4x8ToHalf`, `unpackUnorm2x16ToHalf`, `unpackUnorm4x8ToHalf`
- `on vulkan-lavapipe, its native probe did not run (harness-error)` (11): `coopVecLoad`, `coopVecLoadCoherent`, `coopVecMatMul`, `coopVecMatMulAdd`, `coopVecMatMulAddPacked`, `coopVecMatMulPacked`, `coopVecOuterProductAccumulate`, `coopVecReduceSumAccumulate`, `loadAligned`, `nonuniform`, `storeAligned`
- `on vulkan-lavapipe, slangc writes no SPIR-V for it` (6): `WaveMultiPrefixCountBits`, `cudaBlockDim`, `cudaBlockIdx`, `cudaThreadIdx`, `debugBreak`, `dst`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (4): `clock2x32ARB`, `clockARB`, `getRealtimeClock`, `getRealtimeClockLow`
- `on vulkan-lavapipe, its native probe did not run (invalid)` (2): `InterlockedCompareExchangeFloatBitwise`, `specialization-workgroup-size`

</details>

### SPIR-V output

<details>
<summary>3 untested: function 3</summary>

- `alternative encoding of Frexp, chosen by the compiler`: `FrexpStruct`
- `alternative encoding of Modf, chosen by the compiler`: `ModfStruct`
- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

</details>

<details>
<summary>4 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (invalid)` (2): `pointer-arithmetic`, `pointer-local`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`
- `on vulkan-lavapipe, its native probe did not run (driver-rejected)`: `OpGroupNonUniformPartitionEXT`

</details>

### SPIR-V input

<details>
<summary>1 untested: function 1</summary>

- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

</details>

<details>
<summary>4 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (invalid)` (2): `pointer-arithmetic`, `pointer-local`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`
- `on vulkan-lavapipe, its native probe did not run (driver-rejected)`: `OpGroupNonUniformPartitionEXT`

</details>

### WGSL output

<details>
<summary>1 untested: function 1</summary>

- `the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

</details>

<details>
<summary>8 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (invalid)` (7): `barrier-in-loop`, `shared-2d-array`, `shared-memory`, `shared-memory-in-helper`, `shared-struct-array`, `shared-vector-array`, `specialization-array-size`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`

</details>

### WGSL input

<details>
<summary>1 untested: function 1</summary>

- `the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

</details>

<details>
<summary>8 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (invalid)` (7): `barrier-in-loop`, `shared-2d-array`, `shared-memory`, `shared-memory-in-helper`, `shared-struct-array`, `shared-vector-array`, `specialization-array-size`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through`: `half`

</details>

### CrossGL IR expressiveness

<details>
<summary>56 gaps: 56 refused, 0 wrong</summary>

Refused, by diagnostic:

- `mojo: project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target mojo) [project.translate.undeclared-function]` (17): `mojo/async_copy_arrive`, `mojo/cp_async_bulk_commit_group`, `mojo/cp_async_bulk_wait_group`, `mojo/mbarrier_arrive`, `mojo/mbarrier_arrive_expect_tx_relaxed`, `mojo/mbarrier_arrive_expect_tx_shared`, `mojo/mbarrier_init`, `mojo/mbarrier_test_wait`, `mojo/mbarrier_try_wait_parity_shared`, `mojo/named_barrier`, `mojo/named_barrier_arrive`, `mojo/s_waitcnt`, `mojo/s_waitcnt_barrier`, `mojo/scalb`, `mojo/schedule_barrier`, `mojo/umma_arrive_leader_cta`, `mojo/umma_arrive_peer_cta`
- `slang: project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]` (9): `OpAtomicFAddEXT+OpBitwiseAnd+OpConvertPtrToU+OpIEqual`, `OpBufferPointerEXT+OpUntypedAccessChainKHR`, `OpCompositeExtract`, `slang/getDescriptorFromExplicitHeapIndex`, `slang/getStringHash`, `slang/loadAligned`, `slang/makeTuple`, `slang/storeAligned`, `slang/usesNativeSpirvDescriptorHandle`
- `rust: CrossGL has no spelling for this operation: no CrossGL function returns an optional value` (6): `OpIAdd+OpINotEqual+OpISub+OpSLessThan+OpULessThan`, `OpIAdd+OpINotEqual+OpLogicalEqual+OpSGreaterThan+OpSLessThan`, `OpIAdd+OpINotEqual+OpLogicalNotEqual+OpSLessThan+OpULessThan`, `OpIEqual+OpINotEqual+OpSDiv`, `OpINotEqual+OpISub+OpLogicalEqual+OpSLessThan`, `rust/Vec3::try_normalize`
- `rust: CrossGL has no spelling for this operation: no CrossGL built-in computes it` (4): `GLSL.std.450:Atan2+GLSL.std.450:Sqrt+OpFAdd+OpFMul+OpFNegate+OpFOrdGreaterThan+OpFSub+OpIEqual+OpISub+OpUGreaterThan+OpUMod`, `GLSL.std.450:Atan2+GLSL.std.450:Sqrt+OpFAdd+OpFMul+OpFNegate+OpFOrdGreaterThan+OpIEqual+OpISub+OpUGreaterThan+OpUMod`, `GLSL.std.450:Cos+GLSL.std.450:Sin+OpFAdd+OpFMul+OpFNegate+OpFSub+OpIAdd+OpIEqual+OpISub+OpUGreaterThan+OpULessThan+OpUMod`, `GLSL.std.450:Sqrt+OpBitwiseAnd+OpBitwiseOr+OpFAdd+OpFDiv+OpFMul+OpFOrdLessThanEqual+OpFSub+OpFUnordNotEqual`
- `rust: CrossGL has no spelling for this operation: CrossGL declares a byte-address buffer as a resource, and makes none from a storage buffer or from another` (3): `rust/ByteAddressableBuffer::as_ref`, `rust/ByteAddressableBuffer::from_mut_slice`, `rust/ByteAddressableBuffer::from_slice`
- `mojo: CrossGL has no spelling for this operation: no CrossGL warp reduction applies a function the kernel passes` (2): `mojo/warp.lane_group_reduce`, `mojo/warp.reduce`
- `rust: CrossGL has no spelling for this operation: no CrossGL function converts a matrix to an array` (2): `rust/Mat4::to_cols_array`, `rust/Mat4::to_rows_array`
- `rust: CrossGL has no spelling for this operation: no CrossGL function converts a vector to an array` (2): `rust/Quat::to_array`, `rust/Vec3::to_array`
- `mojo: CrossGL has no AMD instruction scheduling groups`: `mojo/schedule_group_barrier`
- `mojo: CrossGL has no spelling for this operation: CrossGL's compare-and-swap returns the value it found, and compare_exchange returns whether it stored and writes the value it found to its expected argument`: `mojo/Atomic.compare_exchange`
- `mojo: CrossGL has no spelling for this operation: CrossGL's lane match over the whole warp is CUDA's __match_all_sync, which also returns whether the lanes agree through a pointer`: `mojo/warp.match_all`
- `mojo: CrossGL has no spelling for this operation: no CrossGL function returns a quotient and a remainder together`: `mojo/divmod`
- `rust: CrossGL has no spelling for this operation: CrossGL declares an acceleration structure as a resource, and makes none from an address`: `OpConvertUToAccelerationStructureKHR`
- `rust: CrossGL has no spelling for this operation: CrossGL has no closures or function values`: `rust/Vec3::map`
- `rust: CrossGL has no spelling for this operation: no CrossGL function changes an element of a vector in place`: `OpFOrdGreaterThan+OpUMod`
- `rust: CrossGL has no spelling for this operation: no CrossGL function returns a float's mantissa, exponent and sign as integers`: `OpBitwiseAnd+OpBitwiseOr+OpIEqual+OpISub+OpShiftLeftLogical+OpShiftRightLogical`
- `rust: CrossGL has no spelling for this operation: no CrossGL function returns a vector's direction and length together`: `rust/Vec3::normalize_and_length`
- `rust: CrossGL has no spelling for this operation: no CrossGL function returns two vectors orthonormal to a vector`: `rust/Vec3::any_orthonormal_pair`
- `rust: project.translate.undeclared-function: UndeclaredFunctionError: function 'demote_to_helper_invocation' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target rust) [project.translate.undeclared-function]`: `OpDemoteToHelperInvocation`

</details>

<details>
<summary>18 untested: function 18</summary>

- `slang: needs the OptiX SDK headers, which the CUDA toolkit does not include` (8): `slang/GetInstanceTraversable`, `slang/GetTransformListHandle`, `slang/GetTransformListSize`, `slang/GetTraversableChild`, `slang/GetTraversableInstanceId`, `slang/GetTraversableObjectToWorld`, `slang/GetTraversableTransformType`, `slang/GetTraversableWorldToObject`
- `rust: the probe itself is rejected: error: cannot cast between pointer types` (4): `rust/IVec3::chebyshev_distance`, `rust/Mat4::write_cols_to_slice`, `rust/Quat::write_to_slice`, `rust/Vec3::write_to_slice`
- `rust: the probe itself is rejected: error: checked mul is not supported yet` (2): `rust/IVec3::checked_mul`, `rust/IVec3::saturating_mul`
- `rust: the probe itself is rejected: error: Fdim not supported yet`: `rust/abs_sub`
- `rust: the probe itself is rejected: error: unsupported constant of type 'u128'`: `rust/Mat4::try_inverse`
- `slang: the probe itself is rejected: error: slangc exited with status -11 and no message`: `slang/createDynamicObject`
- `spirv: reserved by the GLSL.std.450 specification, not a valid instruction`: `GLSL.std.450:IMix`

</details>

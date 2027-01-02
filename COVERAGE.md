# CrossTL coverage

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml), which publishes this file on every push to `main` and nightly. Run `python -m tools.coverage run` to measure locally.

Every feature in a pinned upstream feature list gets a generated probe. For output, CrossTL translates a CrossGL probe to the language; for input, it imports a native probe and translates it back. The native SPIR-V probe is the module glslang compiles the GLSL probe to, and its round trip must keep the feature's instruction. The language's reference tool then validates the result:

- **supported**: the reference tool accepts the translation, which keeps the built-ins and decorations the feature needs once compiled and, where it runs, computes what the native probe computes;
- **refused**: CrossTL rejects the feature with a diagnostic;
- **wrong**: CrossTL produces output the reference tool rejects, that loses a built-in or decoration the feature needs or that computes other results, writes a placeholder comment in place of the feature, or fails without a diagnostic;
- **untested**: no probe can be built for the feature yet, or the reference tool rejects the probe itself.

Score = supported / (supported + refused + wrong). Untested features are shown separately and do not count. The CrossGL IR row covers the union of every language's output features, merged into semantic features through the SPIR-V each native probe lowers to; a semantic feature is expressible when its CrossGL probe translates correctly to at least one language that has it, or to valid SPIR-V that lowers to the same semantic feature.

The Executed column counts the compute probes compared on a device or software driver. GLSL ES buffer probes run in llvmpipe's OpenGL ES 3.2 context. A supported compute probe whose translation reads the native probe's input buffers runs next to the native probe on the same inputs, and a translation that binds other resources or writes other results is wrong. HLSL, Slang, WGSL and Rust probes run as the SPIR-V their reference compiler writes for them, and so do GLSL probes that llvmpipe's OpenGL rejects. HLSL probes also run as HLSL on Direct3D 12 WARP, and a row that ran on more than one runtime counts its probes per runtime; a probe that diverges on either is wrong. The harness has no runtime for the language of a compile-only row, so the reference tool alone decides its score; 0 means that no supported probe of the row could run. A linked count is of the GLSL graphics probes and of every GLSL ES and WebGL probe whose native probe and translation Mesa's llvmpipe compiled and linked, each stage alone as a separable program, in an OpenGL 4.5 or OpenGL ES 3.2 context; a translation the driver rejects or cannot link where the native probe links is wrong.

| Language | Direction | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| CUDA | output | 100.0 % | 733 | 0 | 0 | 0 | compile-only |
| CUDA | input | 100.0 % | 733 | 0 | 0 | 0 | compile-only |
| GLSL ES | output | 100.0 % | 553 | 0 | 0 | 4 | 441 on opengles-llvmpipe, 12 on vulkan-lavapipe; 441 linked in opengles-llvmpipe |
| GLSL ES | input | 100.0 % | 553 | 0 | 0 | 4 | 441 on opengles-llvmpipe, 12 on vulkan-lavapipe; 441 linked in opengles-llvmpipe |
| GLSL | output | 100.0 % | 619 | 0 | 0 | 0 | 406 on opengl-llvmpipe, 179 on vulkan-lavapipe; 74 linked in opengl-llvmpipe |
| GLSL | input | 100.0 % | 619 | 0 | 0 | 0 | 406 on opengl-llvmpipe, 179 on vulkan-lavapipe; 74 linked in opengl-llvmpipe |
| HIP | output | 100.0 % | 582 | 0 | 0 | 0 | compile-only |
| HIP | input | 100.0 % | 582 | 0 | 0 | 0 | compile-only |
| HLSL | output | 100.0 % | 842 | 0 | 0 | 0 | 571 on d3d12-warp, 620 on vulkan-lavapipe |
| HLSL | input | 100.0 % | 842 | 0 | 0 | 0 | 571 on d3d12-warp, 620 on vulkan-lavapipe |
| Metal | output | 100.0 % | 560 | 0 | 0 | 0 | 496 on metal-apple |
| Metal | input | 100.0 % | 560 | 0 | 0 | 0 | 496 on metal-apple |
| Mojo | output | 100.0 % | 336 | 0 | 0 | 0 | compile-only |
| Mojo | input | 100.0 % | 336 | 0 | 0 | 0 | compile-only |
| OpenCL C | output | 100.0 % | 752 | 0 | 0 | 0 | 482 on opencl-pocl |
| OpenCL C | input | 100.0 % | 752 | 0 | 0 | 0 | 476 on opencl-pocl |
| Rust | output | 100.0 % | 925 | 0 | 0 | 8 | 864 on vulkan-lavapipe |
| Rust | input | 100.0 % | 925 | 0 | 0 | 8 | 864 on vulkan-lavapipe |
| Slang | output | 100.0 % | 722 | 0 | 0 | 0 | 611 on vulkan-lavapipe |
| Slang | input | 100.0 % | 722 | 0 | 0 | 0 | 611 on vulkan-lavapipe |
| SPIR-V | output | 100.0 % | 582 | 0 | 0 | 1 | 566 on vulkan-lavapipe |
| SPIR-V | input | 100.0 % | 582 | 0 | 0 | 1 | 566 on vulkan-lavapipe |
| WebGL | output | 100.0 % | 299 | 0 | 0 | 0 | 299 on webgl2-swiftshader; 299 linked in opengles-llvmpipe |
| WebGL | input | 100.0 % | 299 | 0 | 0 | 0 | 299 on webgl2-swiftshader; 299 linked in opengles-llvmpipe |
| WGSL | output | 100.0 % | 418 | 0 | 0 | 0 | 407 on vulkan-lavapipe, 11 on webgpu-vulkan |
| WGSL | input | 100.0 % | 418 | 0 | 0 | 0 | 407 on vulkan-lavapipe, 11 on webgpu-vulkan |
| CrossGL IR | expressiveness | 100.0 % | 2050 | 0 | 0 | 5 |  |


Each language also has [a page of its own](languages/index.md) with its scores by category, the translation matrix cells it is the source or target of, and its gaps.

## Translation matrix

CrossTL translates a file of one language straight to another: the source language's frontend imports it to CrossGL and the target language's code generator writes it out. A cell measures this for the features of the source's input row that the target has too, matched by the semantic feature the CrossGL IR row groups features by. CrossTL translates the source's native probe to the target in one call, and the target's reference tool checks the result as it checks the target's output row. WebGL has no storage buffers, so a cell into WebGL translates a probe of a function that reads uniform arrays instead, once the source's own tool accepts it. A feature that the source's input row leaves untested is untested in the source's cells, and so is a stage whose modes the source leaves to the pipeline while the target states them in the shader (Metal tessellation into GLSL). Where both languages lower to SPIR-V (GLSL, GLSL ES, HLSL, Rust, Slang, SPIR-V and WGSL), the native compute probe and its translation can run on Vulkan and must compute the same results. Some WGSL workgroup probes use a WebGPU reference. For a translation from Metal, CUDA, HIP, OpenCL C or Mojo to one of these targets except GLSL ES, the target's own probe of a language construct stands in for the source probe. Other features in those cells and cells into other targets are compile-only.

Rows are source languages and columns are target languages. Each score links to the cell's gaps. A score in italics is the source's input row, which translates back into the source language. `none` marks two languages that share no feature, and an empty cell was not measured. The Coverage workflow measures the matrix nightly and whenever a push to main finds it more than 6 hours old; this one was measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z.

| Source \ Target | CUDA | GLSL ES | GLSL | HIP | HLSL | Metal | Mojo | OpenCL C | Rust | Slang | SPIR-V | WebGL | WGSL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA | *100.0 %* | [100.0 %](pairs/cuda-to-gles.md) | [100.0 %](pairs/cuda-to-glsl.md) | [100.0 %](pairs/cuda-to-hip.md) | [100.0 %](pairs/cuda-to-hlsl.md) | [100.0 %](pairs/cuda-to-metal.md) | [100.0 %](pairs/cuda-to-mojo.md) | [100.0 %](pairs/cuda-to-opencl.md) | [100.0 %](pairs/cuda-to-rust.md) | [100.0 %](pairs/cuda-to-slang.md) | [100.0 %](pairs/cuda-to-spirv.md) | none | [100.0 %](pairs/cuda-to-wgsl.md) |
| GLSL ES | [100.0 %](pairs/gles-to-cuda.md) | *100.0 %* | [100.0 %](pairs/gles-to-glsl.md) | [100.0 %](pairs/gles-to-hip.md) | [100.0 %](pairs/gles-to-hlsl.md) | [100.0 %](pairs/gles-to-metal.md) | [100.0 %](pairs/gles-to-mojo.md) | [100.0 %](pairs/gles-to-opencl.md) | [100.0 %](pairs/gles-to-rust.md) | [100.0 %](pairs/gles-to-slang.md) | [100.0 %](pairs/gles-to-spirv.md) | [100.0 %](pairs/gles-to-webgl.md) | [100.0 %](pairs/gles-to-wgsl.md) |
| GLSL | [100.0 %](pairs/glsl-to-cuda.md) | [100.0 %](pairs/glsl-to-gles.md) | *100.0 %* | [100.0 %](pairs/glsl-to-hip.md) | [100.0 %](pairs/glsl-to-hlsl.md) | [100.0 %](pairs/glsl-to-metal.md) | [100.0 %](pairs/glsl-to-mojo.md) | [100.0 %](pairs/glsl-to-opencl.md) | [100.0 %](pairs/glsl-to-rust.md) | [100.0 %](pairs/glsl-to-slang.md) | [100.0 %](pairs/glsl-to-spirv.md) | [100.0 %](pairs/glsl-to-webgl.md) | [100.0 %](pairs/glsl-to-wgsl.md) |
| HIP | [100.0 %](pairs/hip-to-cuda.md) | [100.0 %](pairs/hip-to-gles.md) | [100.0 %](pairs/hip-to-glsl.md) | *100.0 %* | [100.0 %](pairs/hip-to-hlsl.md) | [100.0 %](pairs/hip-to-metal.md) | [100.0 %](pairs/hip-to-mojo.md) | [100.0 %](pairs/hip-to-opencl.md) | [100.0 %](pairs/hip-to-rust.md) | [100.0 %](pairs/hip-to-slang.md) | [100.0 %](pairs/hip-to-spirv.md) | none | [100.0 %](pairs/hip-to-wgsl.md) |
| HLSL | [100.0 %](pairs/hlsl-to-cuda.md) | [99.8 %](pairs/hlsl-to-gles.md) | [100.0 %](pairs/hlsl-to-glsl.md) | [100.0 %](pairs/hlsl-to-hip.md) | *100.0 %* | [100.0 %](pairs/hlsl-to-metal.md) | [100.0 %](pairs/hlsl-to-mojo.md) | [100.0 %](pairs/hlsl-to-opencl.md) | [100.0 %](pairs/hlsl-to-rust.md) | [100.0 %](pairs/hlsl-to-slang.md) | [100.0 %](pairs/hlsl-to-spirv.md) | [100.0 %](pairs/hlsl-to-webgl.md) | [96.9 %](pairs/hlsl-to-wgsl.md) |
| Metal | [100.0 %](pairs/metal-to-cuda.md) | [99.0 %](pairs/metal-to-gles.md) | [100.0 %](pairs/metal-to-glsl.md) | [100.0 %](pairs/metal-to-hip.md) | [100.0 %](pairs/metal-to-hlsl.md) | *100.0 %* | [100.0 %](pairs/metal-to-mojo.md) | [100.0 %](pairs/metal-to-opencl.md) | [100.0 %](pairs/metal-to-rust.md) | [99.8 %](pairs/metal-to-slang.md) | [100.0 %](pairs/metal-to-spirv.md) | [100.0 %](pairs/metal-to-webgl.md) | [100.0 %](pairs/metal-to-wgsl.md) |
| Mojo | [100.0 %](pairs/mojo-to-cuda.md) | [100.0 %](pairs/mojo-to-gles.md) | [100.0 %](pairs/mojo-to-glsl.md) | [100.0 %](pairs/mojo-to-hip.md) | [100.0 %](pairs/mojo-to-hlsl.md) | [100.0 %](pairs/mojo-to-metal.md) | *100.0 %* | [100.0 %](pairs/mojo-to-opencl.md) | [100.0 %](pairs/mojo-to-rust.md) | [100.0 %](pairs/mojo-to-slang.md) | [100.0 %](pairs/mojo-to-spirv.md) | none | [100.0 %](pairs/mojo-to-wgsl.md) |
| OpenCL C | [100.0 %](pairs/opencl-to-cuda.md) | [100.0 %](pairs/opencl-to-gles.md) | [100.0 %](pairs/opencl-to-glsl.md) | [100.0 %](pairs/opencl-to-hip.md) | [100.0 %](pairs/opencl-to-hlsl.md) | [100.0 %](pairs/opencl-to-metal.md) | [100.0 %](pairs/opencl-to-mojo.md) | *100.0 %* | [99.7 %](pairs/opencl-to-rust.md) | [100.0 %](pairs/opencl-to-slang.md) | [100.0 %](pairs/opencl-to-spirv.md) | none | [100.0 %](pairs/opencl-to-wgsl.md) |
| Rust | [100.0 %](pairs/rust-to-cuda.md) | [100.0 %](pairs/rust-to-gles.md) | [100.0 %](pairs/rust-to-glsl.md) | [100.0 %](pairs/rust-to-hip.md) | [100.0 %](pairs/rust-to-hlsl.md) | [100.0 %](pairs/rust-to-metal.md) | [100.0 %](pairs/rust-to-mojo.md) | [100.0 %](pairs/rust-to-opencl.md) | *100.0 %* | [100.0 %](pairs/rust-to-slang.md) | [100.0 %](pairs/rust-to-spirv.md) | [100.0 %](pairs/rust-to-webgl.md) | [99.0 %](pairs/rust-to-wgsl.md) |
| Slang | [100.0 %](pairs/slang-to-cuda.md) | [99.8 %](pairs/slang-to-gles.md) | [100.0 %](pairs/slang-to-glsl.md) | [100.0 %](pairs/slang-to-hip.md) | [100.0 %](pairs/slang-to-hlsl.md) | [100.0 %](pairs/slang-to-metal.md) | [100.0 %](pairs/slang-to-mojo.md) | [100.0 %](pairs/slang-to-opencl.md) | [99.8 %](pairs/slang-to-rust.md) | *100.0 %* | [100.0 %](pairs/slang-to-spirv.md) | [100.0 %](pairs/slang-to-webgl.md) | [99.7 %](pairs/slang-to-wgsl.md) |
| SPIR-V | [100.0 %](pairs/spirv-to-cuda.md) | [100.0 %](pairs/spirv-to-gles.md) | [100.0 %](pairs/spirv-to-glsl.md) | [100.0 %](pairs/spirv-to-hip.md) | [100.0 %](pairs/spirv-to-hlsl.md) | [100.0 %](pairs/spirv-to-metal.md) | [100.0 %](pairs/spirv-to-mojo.md) | [100.0 %](pairs/spirv-to-opencl.md) | [100.0 %](pairs/spirv-to-rust.md) | [100.0 %](pairs/spirv-to-slang.md) | *100.0 %* | [100.0 %](pairs/spirv-to-webgl.md) | [100.0 %](pairs/spirv-to-wgsl.md) |
| WebGL | [0.0 %](pairs/webgl-to-cuda.md) | [100.0 %](pairs/webgl-to-gles.md) | [100.0 %](pairs/webgl-to-glsl.md) | [0.0 %](pairs/webgl-to-hip.md) | [100.0 %](pairs/webgl-to-hlsl.md) | [100.0 %](pairs/webgl-to-metal.md) | [100.0 %](pairs/webgl-to-mojo.md) | [0.0 %](pairs/webgl-to-opencl.md) | [100.0 %](pairs/webgl-to-rust.md) | [100.0 %](pairs/webgl-to-slang.md) | [100.0 %](pairs/webgl-to-spirv.md) | *100.0 %* | [100.0 %](pairs/webgl-to-wgsl.md) |
| WGSL | [100.0 %](pairs/wgsl-to-cuda.md) | [100.0 %](pairs/wgsl-to-gles.md) | [100.0 %](pairs/wgsl-to-glsl.md) | [100.0 %](pairs/wgsl-to-hip.md) | [100.0 %](pairs/wgsl-to-hlsl.md) | [100.0 %](pairs/wgsl-to-metal.md) | [100.0 %](pairs/wgsl-to-mojo.md) | [100.0 %](pairs/wgsl-to-opencl.md) | [100.0 %](pairs/wgsl-to-rust.md) | [100.0 %](pairs/wgsl-to-slang.md) | [100.0 %](pairs/wgsl-to-spirv.md) | [100.0 %](pairs/wgsl-to-webgl.md) | *100.0 %* |

## Trend

![CrossTL coverage over time per language and direction](trend.svg)

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones. Untested features are left out, and a blank cell means none of the category's features could be measured.

| Language | Direction | compute | control-flow | function | graphics | method | operator | resource | stage | type |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA | output | 31/31 | 60/60 | 512/512 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| CUDA | input | 31/31 | 60/60 | 512/512 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| GLSL ES | output | 41/41 | 59/59 | 225/225 | 44/44 | | 51/51 | 65/65 | 6/6 | 62/62 |
| GLSL ES | input | 41/41 | 59/59 | 225/225 | 44/44 | | 51/51 | 65/65 | 6/6 | 62/62 |
| GLSL | output | 41/41 | 59/59 | 251/251 | 69/69 | | 51/51 | 69/69 | 14/14 | 65/65 |
| GLSL | input | 41/41 | 59/59 | 251/251 | 69/69 | | 51/51 | 69/69 | 14/14 | 65/65 |
| HIP | output | 31/31 | 60/60 | 361/361 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| HIP | input | 31/31 | 60/60 | 361/361 | | | 34/34 | 47/47 | 1/1 | 48/48 |
| HLSL | output | 22/22 | 62/62 | 205/205 | 63/63 | 291/291 | 50/50 | 69/69 | 14/14 | 66/66 |
| HLSL | input | 22/22 | 62/62 | 205/205 | 63/63 | 291/291 | 50/50 | 69/69 | 14/14 | 66/66 |
| Metal | output | 38/38 | 62/62 | 224/224 | 45/45 | | 51/51 | 66/66 | 7/7 | 67/67 |
| Metal | input | 38/38 | 62/62 | 224/224 | 45/45 | | 51/51 | 66/66 | 7/7 | 67/67 |
| Mojo | output | 28/28 | 47/47 | 135/135 | | | 42/42 | 31/31 | 1/1 | 52/52 |
| Mojo | input | 28/28 | 47/47 | 135/135 | | | 42/42 | 31/31 | 1/1 | 52/52 |
| OpenCL C | output | 31/31 | 57/57 | 515/515 | | | 44/44 | 47/47 | 1/1 | 57/57 |
| OpenCL C | input | 31/31 | 57/57 | 515/515 | | | 44/44 | 47/47 | 1/1 | 57/57 |
| Rust | output | 29/29 | 54/54 | 587/587 | 64/64 | | 47/47 | 65/65 | 14/14 | 65/65 |
| Rust | input | 29/29 | 54/54 | 587/587 | 64/64 | | 47/47 | 65/65 | 14/14 | 65/65 |
| Slang | output | 37/37 | 62/62 | 352/352 | 67/67 | | 51/51 | 69/69 | 14/14 | 70/70 |
| Slang | input | 37/37 | 62/62 | 352/352 | 67/67 | | 51/51 | 69/69 | 14/14 | 70/70 |
| SPIR-V | output | 41/41 | 62/62 | 201/201 | 73/73 | | 52/52 | 69/69 | 14/14 | 70/70 |
| SPIR-V | input | 41/41 | 62/62 | 201/201 | 73/73 | | 52/52 | 69/69 | 14/14 | 70/70 |
| WebGL | output | | 58/58 | 89/89 | 12/12 | | 50/50 | 33/33 | 2/2 | 55/55 |
| WebGL | input | | 58/58 | 89/89 | 12/12 | | 50/50 | 33/33 | 2/2 | 55/55 |
| WGSL | output | 34/34 | 56/56 | 146/146 | 16/16 | | 48/48 | 59/59 | 3/3 | 56/56 |
| WGSL | input | 34/34 | 56/56 | 146/146 | 16/16 | | 48/48 | 59/59 | 3/3 | 56/56 |
| CrossGL IR | expressiveness | 41/41 | 62/62 | 1552/1552 | 73/73 | 113/113 | 52/52 | 69/69 | 14/14 | 74/74 |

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
| Metal | [Metal Shading Language 4.1 standard library, from Apple metal version 32023.918 (metalfe-32023.918.1)](https://github.com/CrossGL/crosstl/blob/54b417857cc0770748c41f14ab397bc3fff26223/tools/coverage/features/metal.txt) | this repository |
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

Reference tools: clang Ubuntu clang version 18.1.3 (1ubuntu1), dxc libdxcompiler.so: 1.9(5191-d355aa83)(1.9.0.5191), dxc-preview libdxcompiler.so: 1.10(5373-c4d8f4f9)(1.10.0.5373), glslangValidator Glslang Version: 11:16.6.0, hipcc HIP version: 5.7.31921-0, metal Apple metal version 32023.921 (metalfe-32023.921.6), mojo Mojo 1.2.0 (2016d0cd), naga 30.0.1, nvcc Cuda compilation tools, release 13.0, V13.0.88 (Build cuda_13.0.r13.0/compiler.36424714_0), optix-headers sha256:d50b75bc2ccccb89938558e715d6f0d3b318c75706b341a93dd5da81c3d77878, rust-gpu rust-gpu 0.11.0 (rustc 1.99.0-nightly (d453bdd8f 2026-08-14)), slangc 2026.20, spirv-as SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9, spirv-dis SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9, spirv-val SPIRV-Tools v2026.4 ef96ed763b43b59b33b31b362f09a02b729fa1c9, tint tint (npm webgpu 0.6.2).

## Gaps

Each row's wrong and refused features are grouped by diagnostic. A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`. Untested features are grouped by the reason no probe could measure them.

### GLSL ES output

<details>
<summary>4 untested: graphics 2, type 2</summary>

- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

<details>
<summary>100 supported compute probes a runtime did not run</summary>

- `on opengles-llvmpipe, its native probe is rejected by the OpenGL driver` (99): `array-of-textures-nonuniform-index`, `barycentric-coordinate`, `control-attribute`, `half`, `int16`, `int8`, `integer-promotion`, `num-subgroups`, `num-subgroups-in-helper`, `shading-rate`, `subgroup-id`, `subgroup-id-in-helper`, `subgroup-invocation-id`, `subgroup-invocation-id-in-helper`, `subgroup-size`, `subgroup-size-in-helper`, `subgroupAdd`, `subgroupAll`, `subgroupAllEqual`, `subgroupAnd`, `subgroupAny`, `subgroupBallot`, `subgroupBallotBitCount`, `subgroupBallotBitExtract`, `subgroupBallotExclusiveBitCount`, `subgroupBallotFindLSB`, `subgroupBallotFindMSB`, `subgroupBallotInclusiveBitCount`, `subgroupBarrier`, `subgroupBroadcast`, `subgroupBroadcastFirst`, `subgroupClusteredAdd`, `subgroupClusteredAnd`, `subgroupClusteredMax`, `subgroupClusteredMin`, `subgroupClusteredMul`, `subgroupClusteredOr`, `subgroupClusteredRotate`, `subgroupClusteredXor`, `subgroupElect`, `subgroupExclusiveAdd`, `subgroupExclusiveAnd`, `subgroupExclusiveMax`, `subgroupExclusiveMin`, `subgroupExclusiveMul`, `subgroupExclusiveOr`, `subgroupExclusiveXor`, `subgroupInclusiveAdd`, `subgroupInclusiveAnd`, `subgroupInclusiveMax`, `subgroupInclusiveMin`, `subgroupInclusiveMul`, `subgroupInclusiveOr`, `subgroupInclusiveXor`, `subgroupInverseBallot`, `subgroupMax`, `subgroupMemoryBarrier`, `subgroupMemoryBarrierBuffer`, `subgroupMemoryBarrierImage`, `subgroupMemoryBarrierShared`, `subgroupMin`, `subgroupMul`, `subgroupOr`, `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`, `subgroupQuadAll`, `subgroupQuadAny`, `subgroupQuadBroadcast`, `subgroupQuadSwapDiagonal`, `subgroupQuadSwapHorizontal`, `subgroupQuadSwapVertical`, `subgroupRotate`, `subgroupShuffle`, `subgroupShuffleDown`, `subgroupShuffleUp`, `subgroupShuffleXor`, `subgroupXor`, `uint16`, `uint8`
- `it is GLSL for Vulkan, which OpenGL does not compile`: `subpassLoad`

</details>

### GLSL ES input

<details>
<summary>4 untested: graphics 2, type 2</summary>

- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

</details>

<details>
<summary>100 supported compute probes a runtime did not run</summary>

- `on opengles-llvmpipe, its native probe is rejected by the OpenGL driver` (99): `array-of-textures-nonuniform-index`, `barycentric-coordinate`, `control-attribute`, `half`, `int16`, `int8`, `integer-promotion`, `num-subgroups`, `num-subgroups-in-helper`, `shading-rate`, `subgroup-id`, `subgroup-id-in-helper`, `subgroup-invocation-id`, `subgroup-invocation-id-in-helper`, `subgroup-size`, `subgroup-size-in-helper`, `subgroupAdd`, `subgroupAll`, `subgroupAllEqual`, `subgroupAnd`, `subgroupAny`, `subgroupBallot`, `subgroupBallotBitCount`, `subgroupBallotBitExtract`, `subgroupBallotExclusiveBitCount`, `subgroupBallotFindLSB`, `subgroupBallotFindMSB`, `subgroupBallotInclusiveBitCount`, `subgroupBarrier`, `subgroupBroadcast`, `subgroupBroadcastFirst`, `subgroupClusteredAdd`, `subgroupClusteredAnd`, `subgroupClusteredMax`, `subgroupClusteredMin`, `subgroupClusteredMul`, `subgroupClusteredOr`, `subgroupClusteredRotate`, `subgroupClusteredXor`, `subgroupElect`, `subgroupExclusiveAdd`, `subgroupExclusiveAnd`, `subgroupExclusiveMax`, `subgroupExclusiveMin`, `subgroupExclusiveMul`, `subgroupExclusiveOr`, `subgroupExclusiveXor`, `subgroupInclusiveAdd`, `subgroupInclusiveAnd`, `subgroupInclusiveMax`, `subgroupInclusiveMin`, `subgroupInclusiveMul`, `subgroupInclusiveOr`, `subgroupInclusiveXor`, `subgroupInverseBallot`, `subgroupMax`, `subgroupMemoryBarrier`, `subgroupMemoryBarrierBuffer`, `subgroupMemoryBarrierImage`, `subgroupMemoryBarrierShared`, `subgroupMin`, `subgroupMul`, `subgroupOr`, `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`, `subgroupQuadAll`, `subgroupQuadAny`, `subgroupQuadBroadcast`, `subgroupQuadSwapDiagonal`, `subgroupQuadSwapHorizontal`, `subgroupQuadSwapVertical`, `subgroupRotate`, `subgroupShuffle`, `subgroupShuffleDown`, `subgroupShuffleUp`, `subgroupShuffleXor`, `subgroupXor`, `uint16`, `uint8`
- `it is GLSL for Vulkan, which OpenGL does not compile`: `subpassLoad`

</details>

### GLSL output

<details>
<summary>29 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (22): `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`
- `on opengl-llvmpipe, its native probe is rejected by the OpenGL driver` (4): `barycentric-coordinate`, `rasterizer-ordered-buffer`, `rasterizer-ordered-image`, `shading-rate`
- `it is GLSL for Vulkan, which OpenGL does not compile`: `subpassLoad`
- `llvmpipe's OpenGL has no intersection stage`: `intersection`
- `llvmpipe's OpenGL has no ray-generation stage`: `ray-generation`

</details>

### GLSL input

<details>
<summary>29 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (22): `subgroupPartitionNV`, `subgroupPartitionedAddNV`, `subgroupPartitionedAndNV`, `subgroupPartitionedExclusiveAddNV`, `subgroupPartitionedExclusiveAndNV`, `subgroupPartitionedExclusiveMaxNV`, `subgroupPartitionedExclusiveMinNV`, `subgroupPartitionedExclusiveMulNV`, `subgroupPartitionedExclusiveOrNV`, `subgroupPartitionedExclusiveXorNV`, `subgroupPartitionedInclusiveAddNV`, `subgroupPartitionedInclusiveAndNV`, `subgroupPartitionedInclusiveMaxNV`, `subgroupPartitionedInclusiveMinNV`, `subgroupPartitionedInclusiveMulNV`, `subgroupPartitionedInclusiveOrNV`, `subgroupPartitionedInclusiveXorNV`, `subgroupPartitionedMaxNV`, `subgroupPartitionedMinNV`, `subgroupPartitionedMulNV`, `subgroupPartitionedOrNV`, `subgroupPartitionedXorNV`
- `on opengl-llvmpipe, its native probe is rejected by the OpenGL driver` (4): `barycentric-coordinate`, `rasterizer-ordered-buffer`, `rasterizer-ordered-image`, `shading-rate`
- `it is GLSL for Vulkan, which OpenGL does not compile`: `subpassLoad`
- `llvmpipe's OpenGL has no intersection stage`: `intersection`
- `llvmpipe's OpenGL has no ray-generation stage`: `ray-generation`

</details>

### HLSL output

<details>
<summary>96 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, dxc writes no SPIR-V for it` (49): `AddUint64`, `DebugBreak`, `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`, `GetGroupWaveCount`, `GetGroupWaveIndex`, `InterlockedCompareExchangeFloatBitwise`, `InterlockedCompareStoreFloatBitwise`, `IsHelperLane`, `RWByteAddressBuffer.InterlockedAdd64`, `RWByteAddressBuffer.InterlockedAnd64`, `RWByteAddressBuffer.InterlockedCompareExchange64`, `RWByteAddressBuffer.InterlockedCompareExchangeFloatBitwise`, `RWByteAddressBuffer.InterlockedCompareStore64`, `RWByteAddressBuffer.InterlockedCompareStoreFloatBitwise`, `RWByteAddressBuffer.InterlockedExchange64`, `RWByteAddressBuffer.InterlockedExchangeFloat`, `RWByteAddressBuffer.InterlockedMax64`, `RWByteAddressBuffer.InterlockedMin64`, `RWByteAddressBuffer.InterlockedOr64`, `RWByteAddressBuffer.InterlockedXor64`, `RWTexture2DMS.GetDimensions`, `RWTexture2DMS.GetSamplePosition`, `RWTexture2DMS.Load`, `RWTexture2DMSArray.GetDimensions`, `RWTexture2DMSArray.GetSamplePosition`, `RWTexture2DMSArray.Load`, `RayQuery.CandidateClusterID`, `RayQuery.CandidateTriangleObjectPositions`, `RayQuery.CommittedClusterID`, `RayQuery.CommittedTriangleObjectPositions`, `Texture2D.GatherCmpAlpha`, `Texture2D.GatherCmpBlue`, `Texture2D.GatherCmpGreen`, `Texture2D.GatherRaw`, `Texture2DArray.GatherCmpAlpha`, `Texture2DArray.GatherCmpBlue`, `Texture2DArray.GatherCmpGreen`, `Texture2DArray.GatherRaw`, `TextureCUBE.GatherCmpAlpha`, `TextureCUBE.GatherCmpBlue`, `TextureCUBE.GatherCmpGreen`, `TextureCUBEArray.GatherCmpAlpha`, `TextureCUBEArray.GatherCmpBlue`, `TextureCUBEArray.GatherCmpGreen`, `WaveMultiPrefixCountBits`, `dx::IsDebuggerPresent`
- `on d3d12-warp, it reads a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (6): `WaveMatch`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`
- `on d3d12-warp, its native probe did not run (harness-error)` (4): `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`
- `on d3d12-warp, its native probe did not run (invalid)`: `printf`

</details>

### HLSL input

<details>
<summary>96 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, dxc writes no SPIR-V for it` (49): `AddUint64`, `DebugBreak`, `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`, `GetGroupWaveCount`, `GetGroupWaveIndex`, `InterlockedCompareExchangeFloatBitwise`, `InterlockedCompareStoreFloatBitwise`, `IsHelperLane`, `RWByteAddressBuffer.InterlockedAdd64`, `RWByteAddressBuffer.InterlockedAnd64`, `RWByteAddressBuffer.InterlockedCompareExchange64`, `RWByteAddressBuffer.InterlockedCompareExchangeFloatBitwise`, `RWByteAddressBuffer.InterlockedCompareStore64`, `RWByteAddressBuffer.InterlockedCompareStoreFloatBitwise`, `RWByteAddressBuffer.InterlockedExchange64`, `RWByteAddressBuffer.InterlockedExchangeFloat`, `RWByteAddressBuffer.InterlockedMax64`, `RWByteAddressBuffer.InterlockedMin64`, `RWByteAddressBuffer.InterlockedOr64`, `RWByteAddressBuffer.InterlockedXor64`, `RWTexture2DMS.GetDimensions`, `RWTexture2DMS.GetSamplePosition`, `RWTexture2DMS.Load`, `RWTexture2DMSArray.GetDimensions`, `RWTexture2DMSArray.GetSamplePosition`, `RWTexture2DMSArray.Load`, `RayQuery.CandidateClusterID`, `RayQuery.CandidateTriangleObjectPositions`, `RayQuery.CommittedClusterID`, `RayQuery.CommittedTriangleObjectPositions`, `Texture2D.GatherCmpAlpha`, `Texture2D.GatherCmpBlue`, `Texture2D.GatherCmpGreen`, `Texture2D.GatherRaw`, `Texture2DArray.GatherCmpAlpha`, `Texture2DArray.GatherCmpBlue`, `Texture2DArray.GatherCmpGreen`, `Texture2DArray.GatherRaw`, `TextureCUBE.GatherCmpAlpha`, `TextureCUBE.GatherCmpBlue`, `TextureCUBE.GatherCmpGreen`, `TextureCUBEArray.GatherCmpAlpha`, `TextureCUBEArray.GatherCmpBlue`, `TextureCUBEArray.GatherCmpGreen`, `WaveMultiPrefixCountBits`, `dx::IsDebuggerPresent`
- `on d3d12-warp, it reads a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (40): `RayQuery.Abort`, `RayQuery.CandidateGeometryIndex`, `RayQuery.CandidateInstanceContributionToHitGroupIndex`, `RayQuery.CandidateInstanceID`, `RayQuery.CandidateInstanceIndex`, `RayQuery.CandidateObjectRayDirection`, `RayQuery.CandidateObjectRayOrigin`, `RayQuery.CandidateObjectToWorld3x4`, `RayQuery.CandidateObjectToWorld4x3`, `RayQuery.CandidatePrimitiveIndex`, `RayQuery.CandidateProceduralPrimitiveNonOpaque`, `RayQuery.CandidateTriangleBarycentrics`, `RayQuery.CandidateTriangleFrontFace`, `RayQuery.CandidateTriangleRayT`, `RayQuery.CandidateType`, `RayQuery.CandidateWorldToObject3x4`, `RayQuery.CandidateWorldToObject4x3`, `RayQuery.CommitNonOpaqueTriangleHit`, `RayQuery.CommitProceduralPrimitiveHit`, `RayQuery.CommittedGeometryIndex`, `RayQuery.CommittedInstanceContributionToHitGroupIndex`, `RayQuery.CommittedInstanceID`, `RayQuery.CommittedInstanceIndex`, `RayQuery.CommittedObjectRayDirection`, `RayQuery.CommittedObjectRayOrigin`, `RayQuery.CommittedObjectToWorld3x4`, `RayQuery.CommittedObjectToWorld4x3`, `RayQuery.CommittedPrimitiveIndex`, `RayQuery.CommittedRayT`, `RayQuery.CommittedStatus`, `RayQuery.CommittedTriangleBarycentrics`, `RayQuery.CommittedTriangleFrontFace`, `RayQuery.CommittedWorldToObject3x4`, `RayQuery.CommittedWorldToObject4x3`, `RayQuery.Proceed`, `RayQuery.RayFlags`, `RayQuery.RayTMin`, `RayQuery.TraceRayInline`, `RayQuery.WorldRayDirection`, `RayQuery.WorldRayOrigin`
- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (6): `WaveMatch`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`
- `on d3d12-warp, its native probe did not run (harness-error)` (4): `FeedbackTexture2D.WriteSamplerFeedbackGrad`, `FeedbackTexture2D.WriteSamplerFeedbackLevel`, `FeedbackTexture2DArray.WriteSamplerFeedbackGrad`, `FeedbackTexture2DArray.WriteSamplerFeedbackLevel`
- `on d3d12-warp, its native probe did not run (invalid)`: `printf`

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

### Rust output

<details>
<summary>8 untested: function 8</summary>

- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: cannot cast between pointer types`: `IVec3::chebyshev_distance`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

</details>

<details>
<summary>2 supported compute probes a runtime did not run</summary>

- `the acceleration structure address is synthetic` (2): `AccelerationStructure::from_u64`, `AccelerationStructure::from_vec`

</details>

### Rust input

<details>
<summary>8 untested: function 8</summary>

- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: cannot cast between pointer types`: `IVec3::chebyshev_distance`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

</details>

<details>
<summary>3 supported compute probes a runtime did not run</summary>

- `the acceleration structure address is synthetic` (2): `AccelerationStructure::from_u64`, `AccelerationStructure::from_vec`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats`: `RayQuery::initialize`

</details>

### Slang output

<details>
<summary>59 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (31): `QuadAll`, `QuadAny`, `WaveMatch`, `WaveMultiBitAnd`, `WaveMultiBitOr`, `WaveMultiBitXor`, `WaveMultiMax`, `WaveMultiMin`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixExclusiveBitAnd`, `WaveMultiPrefixExclusiveBitOr`, `WaveMultiPrefixExclusiveBitXor`, `WaveMultiPrefixExclusiveMax`, `WaveMultiPrefixExclusiveMin`, `WaveMultiPrefixExclusiveProduct`, `WaveMultiPrefixExclusiveSum`, `WaveMultiPrefixInclusiveBitAnd`, `WaveMultiPrefixInclusiveBitOr`, `WaveMultiPrefixInclusiveBitXor`, `WaveMultiPrefixInclusiveMax`, `WaveMultiPrefixInclusiveMin`, `WaveMultiPrefixInclusiveProduct`, `WaveMultiPrefixInclusiveSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`, `WaveMultiProduct`, `WaveMultiSum`, `coopVecLoadGroupshared`, `getDescriptorFromDescriptorHeapEXT`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (8): `InterlockedAddF16Emulated`, `InterlockedAddF16x2`, `asfloat16`, `f32tof16_`, `unpackSnorm2x16ToHalf`, `unpackSnorm4x8ToHalf`, `unpackUnorm2x16ToHalf`, `unpackUnorm4x8ToHalf`
- `on vulkan-lavapipe, its native probe did not run (harness-error)` (8): `coopVecLoad`, `coopVecLoadCoherent`, `coopVecMatMul`, `coopVecMatMulAdd`, `coopVecMatMulAddPacked`, `coopVecMatMulPacked`, `coopVecOuterProductAccumulate`, `coopVecReduceSumAccumulate`
- `on vulkan-lavapipe, slangc writes no SPIR-V for it` (6): `WaveMultiPrefixCountBits`, `cudaBlockDim`, `cudaBlockIdx`, `cudaThreadIdx`, `debugBreak`, `dst`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (4): `clock2x32ARB`, `clockARB`, `getRealtimeClock`, `getRealtimeClockLow`
- `on vulkan-lavapipe, OpAbortKHR terminates shader execution with a message to the host`: `abort`
- `on vulkan-lavapipe, its native probe did not run (invalid)`: `InterlockedCompareExchangeFloatBitwise`

</details>

### Slang input

<details>
<summary>59 supported compute probes a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)` (31): `QuadAll`, `QuadAny`, `WaveMatch`, `WaveMultiBitAnd`, `WaveMultiBitOr`, `WaveMultiBitXor`, `WaveMultiMax`, `WaveMultiMin`, `WaveMultiPrefixBitAnd`, `WaveMultiPrefixBitOr`, `WaveMultiPrefixBitXor`, `WaveMultiPrefixExclusiveBitAnd`, `WaveMultiPrefixExclusiveBitOr`, `WaveMultiPrefixExclusiveBitXor`, `WaveMultiPrefixExclusiveMax`, `WaveMultiPrefixExclusiveMin`, `WaveMultiPrefixExclusiveProduct`, `WaveMultiPrefixExclusiveSum`, `WaveMultiPrefixInclusiveBitAnd`, `WaveMultiPrefixInclusiveBitOr`, `WaveMultiPrefixInclusiveBitXor`, `WaveMultiPrefixInclusiveMax`, `WaveMultiPrefixInclusiveMin`, `WaveMultiPrefixInclusiveProduct`, `WaveMultiPrefixInclusiveSum`, `WaveMultiPrefixProduct`, `WaveMultiPrefixSum`, `WaveMultiProduct`, `WaveMultiSum`, `coopVecLoadGroupshared`, `getDescriptorFromDescriptorHeapEXT`
- `on vulkan-lavapipe, its SPIR-V declares a 16-bit float, which lavapipe does not round through` (8): `InterlockedAddF16Emulated`, `InterlockedAddF16x2`, `asfloat16`, `f32tof16_`, `unpackSnorm2x16ToHalf`, `unpackSnorm4x8ToHalf`, `unpackUnorm2x16ToHalf`, `unpackUnorm4x8ToHalf`
- `on vulkan-lavapipe, its native probe did not run (harness-error)` (8): `coopVecLoad`, `coopVecLoadCoherent`, `coopVecMatMul`, `coopVecMatMulAdd`, `coopVecMatMulAddPacked`, `coopVecMatMulPacked`, `coopVecOuterProductAccumulate`, `coopVecReduceSumAccumulate`
- `on vulkan-lavapipe, slangc writes no SPIR-V for it` (6): `WaveMultiPrefixCountBits`, `cudaBlockDim`, `cudaBlockIdx`, `cudaThreadIdx`, `debugBreak`, `dst`
- `on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats` (4): `clock2x32ARB`, `clockARB`, `getRealtimeClock`, `getRealtimeClockLow`
- `on vulkan-lavapipe, OpAbortKHR terminates shader execution with a message to the host`: `abort`
- `on vulkan-lavapipe, its native probe did not run (invalid)`: `InterlockedCompareExchangeFloatBitwise`

</details>

### SPIR-V output

<details>
<summary>1 untested: function 1</summary>

- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

</details>

<details>
<summary>1 supported compute probe a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)`: `OpGroupNonUniformPartitionEXT`

</details>

### SPIR-V input

<details>
<summary>1 untested: function 1</summary>

- `reserved by the GLSL.std.450 specification, not a valid instruction`: `IMix`

</details>

<details>
<summary>1 supported compute probe a runtime did not run</summary>

- `on vulkan-lavapipe, its native probe did not run (driver-rejected)`: `OpGroupNonUniformPartitionEXT`

</details>

### CrossGL IR expressiveness

<details>
<summary>5 untested: function 5</summary>

- `rust: the probe itself is rejected: error: checked mul is not supported yet` (2): `rust/IVec3::checked_mul`, `rust/IVec3::saturating_mul`
- `rust: the probe itself is rejected: error: cannot cast between pointer types`: `rust/IVec3::chebyshev_distance`
- `rust: the probe itself is rejected: error: unsupported constant of type 'u128'`: `rust/Mat4::try_inverse`
- `spirv: reserved by the GLSL.std.450 specification, not a valid instruction`: `GLSL.std.450:IMix`

</details>

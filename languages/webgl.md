<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# WebGL

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/webgl.rst) describes how CrossTL translates WebGL.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 299 | 0 | 0 | 0 | 299 on webgl2-swiftshader; 299 linked in opengles-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |
| input | 100.0 % | 299 | 0 | 0 | 0 | 299 on webgl2-swiftshader; 299 linked in opengles-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |

## Feature lists

- [ANGLE's GLSL ES built-in function table](https://github.com/google/angle/blob/1ff891807e391d842c33d552ea26ab26b5341ef4/src/compiler/translator/builtin_function_declarations.txt), pinned at `1ff891807e39`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| control-flow | 58/58 | 58/58 |
| function | 89/89 | 89/89 |
| graphics | 12/12 | 12/12 |
| operator | 50/50 | 50/50 |
| resource | 33/33 | 33/33 |
| stage | 2/2 | 2/2 |
| type | 55/55 | 55/55 |

## Translation pairs

The cells of the translation matrix that translate WebGL straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| WebGL | CUDA | [0.0 %](../pairs/webgl-to-cuda.md) | 0 | 178 | 0 | 0 | compile-only |
| WebGL | GLSL ES | [100.0 %](../pairs/webgl-to-gles.md) | 299 | 0 | 0 | 0 | yes |
| WebGL | GLSL | [100.0 %](../pairs/webgl-to-glsl.md) | 299 | 0 | 0 | 0 | yes |
| WebGL | HIP | [0.0 %](../pairs/webgl-to-hip.md) | 0 | 178 | 0 | 0 | compile-only |
| WebGL | HLSL | [100.0 %](../pairs/webgl-to-hlsl.md) | 258 | 0 | 0 | 0 | compile-only |
| WebGL | Metal | [100.0 %](../pairs/webgl-to-metal.md) | 262 | 0 | 0 | 0 | compile-only |
| WebGL | Mojo | [100.0 %](../pairs/webgl-to-mojo.md) | 171 | 0 | 0 | 0 | compile-only |
| WebGL | OpenCL C | [0.0 %](../pairs/webgl-to-opencl.md) | 0 | 191 | 0 | 0 | compile-only |
| WebGL | Rust | [100.0 %](../pairs/webgl-to-rust.md) | 254 | 0 | 0 | 0 | compile-only |
| WebGL | Slang | [100.0 %](../pairs/webgl-to-slang.md) | 267 | 0 | 0 | 0 | compile-only |
| WebGL | SPIR-V | [100.0 %](../pairs/webgl-to-spirv.md) | 298 | 0 | 0 | 0 | compile-only |
| WebGL | WGSL | [100.0 %](../pairs/webgl-to-wgsl.md) | 257 | 0 | 0 | 0 | compile-only |
| GLSL ES | WebGL | [100.0 %](../pairs/gles-to-webgl.md) | 22 | 0 | 0 | 0 | yes |
| GLSL | WebGL | [100.0 %](../pairs/glsl-to-webgl.md) | 22 | 0 | 0 | 0 | yes |
| HLSL | WebGL | [100.0 %](../pairs/hlsl-to-webgl.md) | 15 | 0 | 0 | 0 | yes |
| Metal | WebGL | [100.0 %](../pairs/metal-to-webgl.md) | 18 | 0 | 0 | 0 | compile-only |
| Rust | WebGL | [100.0 %](../pairs/rust-to-webgl.md) | 18 | 0 | 0 | 0 | compile-only |
| Slang | WebGL | [100.0 %](../pairs/slang-to-webgl.md) | 17 | 0 | 0 | 0 | yes |
| SPIR-V | WebGL | [100.0 %](../pairs/spirv-to-webgl.md) | 20 | 0 | 0 | 0 | compile-only |
| WGSL | WebGL | [100.0 %](../pairs/wgsl-to-webgl.md) | 15 | 0 | 0 | 0 | yes |

<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# GLSL ES

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 553 | 0 | 0 | 4 | 441 on opengles-llvmpipe, 12 on vulkan-lavapipe; 441 linked in opengles-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |
| input | 100.0 % | 553 | 0 | 0 | 4 | 441 on opengles-llvmpipe, 12 on vulkan-lavapipe; 441 linked in opengles-llvmpipe | glslangValidator (Glslang Version: 11:16.6.0) |

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 41/41 | 41/41 |
| control-flow | 59/59 | 59/59 |
| function | 225/225 | 225/225 |
| graphics | 44/44 | 44/44 |
| operator | 51/51 | 51/51 |
| resource | 65/65 | 65/65 |
| stage | 6/6 | 6/6 |
| type | 62/62 | 62/62 |

## Translation pairs

The cells of the translation matrix that translate GLSL ES straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| GLSL ES | CUDA | [100.0 %](../pairs/gles-to-cuda.md) | 253 | 0 | 0 | 2 | compile-only |
| GLSL ES | GLSL | [100.0 %](../pairs/gles-to-glsl.md) | 553 | 0 | 0 | 4 | yes |
| GLSL ES | HIP | [100.0 %](../pairs/gles-to-hip.md) | 254 | 0 | 0 | 2 | compile-only |
| GLSL ES | HLSL | [100.0 %](../pairs/gles-to-hlsl.md) | 393 | 0 | 0 | 4 | yes |
| GLSL ES | Metal | [100.0 %](../pairs/gles-to-metal.md) | 399 | 0 | 0 | 4 | compile-only |
| GLSL ES | Mojo | [100.0 %](../pairs/gles-to-mojo.md) | 240 | 0 | 0 | 2 | compile-only |
| GLSL ES | OpenCL C | [100.0 %](../pairs/gles-to-opencl.md) | 291 | 0 | 0 | 2 | yes |
| GLSL ES | Rust | [100.0 %](../pairs/gles-to-rust.md) | 421 | 0 | 0 | 2 | yes |
| GLSL ES | Slang | [100.0 %](../pairs/gles-to-slang.md) | 452 | 0 | 0 | 4 | yes |
| GLSL ES | SPIR-V | [100.0 %](../pairs/gles-to-spirv.md) | 483 | 0 | 0 | 4 | yes |
| GLSL ES | WebGL | [100.0 %](../pairs/gles-to-webgl.md) | 22 | 0 | 0 | 0 | yes |
| GLSL ES | WGSL | [100.0 %](../pairs/gles-to-wgsl.md) | 366 | 0 | 0 | 0 | yes |
| CUDA | GLSL ES | [100.0 %](../pairs/cuda-to-gles.md) | 255 | 0 | 0 | 2 | compile-only |
| GLSL | GLSL ES | [100.0 %](../pairs/glsl-to-gles.md) | 556 | 0 | 0 | 4 | yes |
| HIP | GLSL ES | [100.0 %](../pairs/hip-to-gles.md) | 256 | 0 | 0 | 2 | compile-only |
| HLSL | GLSL ES | [99.8 %](../pairs/hlsl-to-gles.md) | 409 | 1 | 0 | 4 | yes |
| Metal | GLSL ES | [99.0 %](../pairs/metal-to-gles.md) | 408 | 4 | 0 | 7 | compile-only |
| Mojo | GLSL ES | [100.0 %](../pairs/mojo-to-gles.md) | 246 | 0 | 0 | 2 | compile-only |
| OpenCL C | GLSL ES | [100.0 %](../pairs/opencl-to-gles.md) | 308 | 0 | 0 | 2 | yes |
| Rust | GLSL ES | [100.0 %](../pairs/rust-to-gles.md) | 448 | 0 | 0 | 2 | yes |
| Slang | GLSL ES | [99.8 %](../pairs/slang-to-gles.md) | 470 | 1 | 0 | 4 | yes |
| SPIR-V | GLSL ES | [100.0 %](../pairs/spirv-to-gles.md) | 470 | 0 | 0 | 4 | yes |
| WebGL | GLSL ES | [100.0 %](../pairs/webgl-to-gles.md) | 299 | 0 | 0 | 0 | yes |
| WGSL | GLSL ES | [100.0 %](../pairs/wgsl-to-gles.md) | 366 | 0 | 0 | 0 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Untested, by reason:

- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

### Input

Untested, by reason:

- `the probe itself is rejected: ERROR: 0:2: '#extension' : extension not supported: GL_NV_fragment_shader_interlock` (2): `rasterizer-ordered-buffer`, `rasterizer-ordered-image`
- `the probe itself is rejected: ERROR: 0:10: '64-bit integer' : not supported with this profile: es`: `int64`
- `the probe itself is rejected: ERROR: 0:10: '64-bit unsigned integer' : not supported with this profile: es`: `uint64`

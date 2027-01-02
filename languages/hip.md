<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# HIP

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/hip.rst) describes how CrossTL translates HIP.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 582 | 0 | 0 | 0 | compile-only | hipcc (HIP version: 5.7.31921-0) |
| input | 100.0 % | 582 | 0 | 0 | 0 | compile-only | hipcc (HIP version: 5.7.31921-0) |

## Feature lists

- [LLVM 17.0.6 device-side HIP math functions and intrinsics](https://github.com/llvm/llvm-project/blob/6009708b4367171ccdbf4b5905cb6a803753fe18/clang/lib/Headers/__clang_hip_math.h), pinned at `6009708b4367`
- [ROCm 5.7.1 HIP atomic functions](https://github.com/ROCm/clr/blob/1949b1621a802ffb1492616adbae6154bfbe64ef/hipamd/include/hip/amd_detail/amd_hip_atomic.h), pinned at `1949b1621a80`
- [ROCm 5.7.1 HIP device functions (integer intrinsics, conversions, barriers)](https://github.com/ROCm/clr/blob/1949b1621a802ffb1492616adbae6154bfbe64ef/hipamd/include/hip/amd_detail/amd_device_functions.h), pinned at `1949b1621a80`
- [ROCm 5.7.1 HIP warp shuffles and lane permutes](https://github.com/ROCm/clr/blob/1949b1621a802ffb1492616adbae6154bfbe64ef/hipamd/include/hip/amd_detail/amd_warp_functions.h), pinned at `1949b1621a80`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 31/31 | 31/31 |
| control-flow | 60/60 | 60/60 |
| function | 361/361 | 361/361 |
| operator | 34/34 | 34/34 |
| resource | 47/47 | 47/47 |
| stage | 1/1 | 1/1 |
| type | 48/48 | 48/48 |

## Translation pairs

The cells of the translation matrix that translate HIP straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| HIP | CUDA | [100.0 %](../pairs/hip-to-cuda.md) | 547 | 0 | 0 | 0 | compile-only |
| HIP | GLSL ES | [100.0 %](../pairs/hip-to-gles.md) | 256 | 0 | 0 | 2 | compile-only |
| HIP | GLSL | [100.0 %](../pairs/hip-to-glsl.md) | 292 | 0 | 0 | 0 | yes |
| HIP | HLSL | [100.0 %](../pairs/hip-to-hlsl.md) | 276 | 0 | 0 | 0 | yes |
| HIP | Metal | [100.0 %](../pairs/hip-to-metal.md) | 275 | 0 | 0 | 0 | compile-only |
| HIP | Mojo | [100.0 %](../pairs/hip-to-mojo.md) | 287 | 0 | 0 | 0 | compile-only |
| HIP | OpenCL C | [100.0 %](../pairs/hip-to-opencl.md) | 313 | 0 | 0 | 0 | compile-only |
| HIP | Rust | [100.0 %](../pairs/hip-to-rust.md) | 277 | 0 | 0 | 4 | yes |
| HIP | Slang | [100.0 %](../pairs/hip-to-slang.md) | 299 | 0 | 0 | 0 | yes |
| HIP | SPIR-V | [100.0 %](../pairs/hip-to-spirv.md) | 304 | 0 | 0 | 0 | yes |
| HIP | WGSL | [100.0 %](../pairs/hip-to-wgsl.md) | 235 | 0 | 0 | 0 | yes |
| CUDA | HIP | [100.0 %](../pairs/cuda-to-hip.md) | 547 | 0 | 0 | 0 | compile-only |
| GLSL ES | HIP | [100.0 %](../pairs/gles-to-hip.md) | 254 | 0 | 0 | 2 | compile-only |
| GLSL | HIP | [100.0 %](../pairs/glsl-to-hip.md) | 260 | 0 | 0 | 0 | compile-only |
| HLSL | HIP | [100.0 %](../pairs/hlsl-to-hip.md) | 251 | 0 | 0 | 0 | compile-only |
| Metal | HIP | [100.0 %](../pairs/metal-to-hip.md) | 292 | 0 | 0 | 0 | compile-only |
| Mojo | HIP | [100.0 %](../pairs/mojo-to-hip.md) | 239 | 0 | 0 | 0 | compile-only |
| OpenCL C | HIP | [100.0 %](../pairs/opencl-to-hip.md) | 281 | 0 | 0 | 0 | compile-only |
| Rust | HIP | [100.0 %](../pairs/rust-to-hip.md) | 266 | 0 | 0 | 2 | compile-only |
| Slang | HIP | [100.0 %](../pairs/slang-to-hip.md) | 269 | 0 | 0 | 0 | compile-only |
| SPIR-V | HIP | [100.0 %](../pairs/spirv-to-hip.md) | 267 | 0 | 0 | 0 | compile-only |
| WebGL | HIP | [0.0 %](../pairs/webgl-to-hip.md) | 0 | 178 | 0 | 0 | compile-only |
| WGSL | HIP | [100.0 %](../pairs/wgsl-to-hip.md) | 231 | 0 | 0 | 0 | compile-only |

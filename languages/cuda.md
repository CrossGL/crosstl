<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# CUDA

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/cuda.rst) describes how CrossTL translates CUDA.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 727 | 0 | 0 | 0 | compile-only | nvcc: NVIDIA (R) Cuda compiler driver |
| input | 100.0 % | 727 | 0 | 0 | 0 | compile-only | nvcc: NVIDIA (R) Cuda compiler driver |

## Feature lists

- [LLVM 23.1.3 device-side CUDA Math API wrappers](https://github.com/llvm/llvm-project/blob/0d261d1ca552c95a8f007e061c787ac7132fbcbc/clang/lib/Headers/__clang_cuda_math.h), pinned at `0d261d1ca552`
- [LLVM 23.1.3 CUDA intrinsic and atomic wrappers](https://github.com/llvm/llvm-project/blob/0d261d1ca552c95a8f007e061c787ac7132fbcbc/clang/lib/Headers/__clang_cuda_device_functions.h), pinned at `0d261d1ca552`
- [LLVM 23.1.3 CUDA warp, cache-hinted load and store, and funnel shift intrinsics](https://github.com/llvm/llvm-project/blob/0d261d1ca552c95a8f007e061c787ac7132fbcbc/clang/lib/Headers/__clang_cuda_intrinsics.h), pinned at `0d261d1ca552`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 27/27 | 27/27 |
| control-flow | 60/60 | 60/60 |
| function | 512/512 | 512/512 |
| operator | 34/34 | 34/34 |
| resource | 45/45 | 45/45 |
| stage | 1/1 | 1/1 |
| type | 48/48 | 48/48 |

## Translation pairs

The cells of the translation matrix that translate CUDA straight to another language or another language straight to it, measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| CUDA | GLSL ES | [100.0 %](../pairs/cuda-to-gles.md) | 249 | 0 | 0 | 2 | compile-only |
| CUDA | GLSL | [100.0 %](../pairs/cuda-to-glsl.md) | 285 | 0 | 0 | 0 | compile-only |
| CUDA | HIP | [100.0 %](../pairs/cuda-to-hip.md) | 541 | 0 | 0 | 0 | compile-only |
| CUDA | HLSL | [100.0 %](../pairs/cuda-to-hlsl.md) | 270 | 0 | 0 | 0 | compile-only |
| CUDA | Metal | [100.0 %](../pairs/cuda-to-metal.md) | 268 | 0 | 0 | 0 | compile-only |
| CUDA | Mojo | [89.2 %](../pairs/cuda-to-mojo.md) | 248 | 24 | 6 | 0 | compile-only |
| CUDA | Rust | [70.4 %](../pairs/cuda-to-rust.md) | 188 | 54 | 25 | 2 | compile-only |
| CUDA | Slang | [90.8 %](../pairs/cuda-to-slang.md) | 266 | 27 | 0 | 0 | compile-only |
| CUDA | SPIR-V | [98.0 %](../pairs/cuda-to-spirv.md) | 291 | 6 | 0 | 0 | compile-only |
| CUDA | WGSL | [94.3 %](../pairs/cuda-to-wgsl.md) | 215 | 13 | 0 | 0 | compile-only |
| GLSL ES | CUDA | [100.0 %](../pairs/gles-to-cuda.md) | 247 | 0 | 0 | 2 | compile-only |
| GLSL | CUDA | [100.0 %](../pairs/glsl-to-cuda.md) | 253 | 0 | 0 | 0 | compile-only |
| HIP | CUDA | [100.0 %](../pairs/hip-to-cuda.md) | 541 | 0 | 0 | 0 | compile-only |
| HLSL | CUDA | [100.0 %](../pairs/hlsl-to-cuda.md) | 245 | 0 | 0 | 0 | compile-only |
| Metal | CUDA | [100.0 %](../pairs/metal-to-cuda.md) | 285 | 0 | 0 | 0 | compile-only |
| Mojo | CUDA | [77.9 %](../pairs/mojo-to-cuda.md) | 180 | 50 | 1 | 0 | compile-only |
| OpenCL C | CUDA | [95.6 %](../pairs/opencl-to-cuda.md) | 239 | 9 | 2 | 0 | compile-only |
| Rust | CUDA | [86.5 %](../pairs/rust-to-cuda.md) | 225 | 23 | 12 | 1 | compile-only |
| Slang | CUDA | [98.9 %](../pairs/slang-to-cuda.md) | 259 | 3 | 0 | 0 | compile-only |
| SPIR-V | CUDA | [100.0 %](../pairs/spirv-to-cuda.md) | 258 | 0 | 0 | 2 | compile-only |
| WebGL | CUDA | [0.0 %](../pairs/webgl-to-cuda.md) | 0 | 177 | 0 | 0 | compile-only |
| WGSL | CUDA | [96.4 %](../pairs/wgsl-to-cuda.md) | 215 | 8 | 0 | 0 | compile-only |

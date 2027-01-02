<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# OpenCL C

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/opencl.rst) describes how CrossTL translates OpenCL C.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 752 | 0 | 0 | 0 | 482 on opencl-pocl | clang (Ubuntu clang version 18.1.3 (1ubuntu1)) |
| input | 100.0 % | 752 | 0 | 0 | 0 | 476 on opencl-pocl | clang (Ubuntu clang version 18.1.3 (1ubuntu1)) |

## Feature lists

- [LLVM 18.1.3 OpenCL C built-in function declarations](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c.h), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C as_type operators and printf](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c-base.h), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C pipe, enqueue and address-space built-ins](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/Builtins.def), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C keyword operators](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/TokenKinds.def), pinned at `c13b7485b879`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 31/31 | 31/31 |
| control-flow | 57/57 | 57/57 |
| function | 515/515 | 515/515 |
| operator | 44/44 | 44/44 |
| resource | 47/47 | 47/47 |
| stage | 1/1 | 1/1 |
| type | 57/57 | 57/57 |

## Translation pairs

The cells of the translation matrix that translate OpenCL C straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| OpenCL C | CUDA | [100.0 %](../pairs/opencl-to-cuda.md) | 275 | 0 | 0 | 0 | compile-only |
| OpenCL C | GLSL ES | [100.0 %](../pairs/opencl-to-gles.md) | 308 | 0 | 0 | 2 | yes |
| OpenCL C | GLSL | [100.0 %](../pairs/opencl-to-glsl.md) | 314 | 0 | 0 | 0 | yes |
| OpenCL C | HIP | [100.0 %](../pairs/opencl-to-hip.md) | 281 | 0 | 0 | 0 | compile-only |
| OpenCL C | HLSL | [100.0 %](../pairs/opencl-to-hlsl.md) | 272 | 0 | 0 | 0 | yes |
| OpenCL C | Metal | [100.0 %](../pairs/opencl-to-metal.md) | 322 | 0 | 0 | 0 | compile-only |
| OpenCL C | Mojo | [100.0 %](../pairs/opencl-to-mojo.md) | 248 | 0 | 0 | 0 | compile-only |
| OpenCL C | Rust | [99.7 %](../pairs/opencl-to-rust.md) | 309 | 0 | 1 | 4 | yes |
| OpenCL C | Slang | [100.0 %](../pairs/opencl-to-slang.md) | 315 | 0 | 0 | 0 | yes |
| OpenCL C | SPIR-V | [100.0 %](../pairs/opencl-to-spirv.md) | 291 | 0 | 0 | 0 | yes |
| OpenCL C | WGSL | [100.0 %](../pairs/opencl-to-wgsl.md) | 273 | 0 | 0 | 0 | yes |
| CUDA | OpenCL C | [100.0 %](../pairs/cuda-to-opencl.md) | 309 | 0 | 0 | 0 | compile-only |
| GLSL ES | OpenCL C | [100.0 %](../pairs/gles-to-opencl.md) | 291 | 0 | 0 | 2 | yes |
| GLSL | OpenCL C | [100.0 %](../pairs/glsl-to-opencl.md) | 297 | 0 | 0 | 0 | yes |
| HIP | OpenCL C | [100.0 %](../pairs/hip-to-opencl.md) | 313 | 0 | 0 | 0 | compile-only |
| HLSL | OpenCL C | [100.0 %](../pairs/hlsl-to-opencl.md) | 260 | 0 | 0 | 0 | yes |
| Metal | OpenCL C | [100.0 %](../pairs/metal-to-opencl.md) | 314 | 0 | 0 | 0 | compile-only |
| Mojo | OpenCL C | [100.0 %](../pairs/mojo-to-opencl.md) | 243 | 0 | 0 | 0 | compile-only |
| Rust | OpenCL C | [100.0 %](../pairs/rust-to-opencl.md) | 306 | 0 | 0 | 4 | yes |
| Slang | OpenCL C | [100.0 %](../pairs/slang-to-opencl.md) | 304 | 0 | 0 | 0 | yes |
| SPIR-V | OpenCL C | [100.0 %](../pairs/spirv-to-opencl.md) | 276 | 0 | 0 | 0 | yes |
| WebGL | OpenCL C | [0.0 %](../pairs/webgl-to-opencl.md) | 0 | 191 | 0 | 0 | compile-only |
| WGSL | OpenCL C | [100.0 %](../pairs/wgsl-to-opencl.md) | 257 | 0 | 0 | 0 | yes |

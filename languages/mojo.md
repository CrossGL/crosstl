<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# Mojo

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/mojo.rst) describes how CrossTL translates Mojo.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 336 | 0 | 0 | 0 | compile-only | Mojo 1.2.0 (2016d0cd) |
| input | 100.0 % | 336 | 0 | 0 | 0 | compile-only | Mojo 1.2.0 (2016d0cd) |

## Feature lists

- [Mojo 1.2.0 std.atomic functions and Atomic methods](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/atomic/atomic.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 std.atomic public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/atomic/__init__.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 std.bit functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/bit/bit.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 std.bit public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/bit/__init__.mojo), pinned at `527d069ee11a`
- [MAX 26.7.0 max.gpu.primitives.block functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/primitives/block.mojo), pinned at `527d069ee11a`
- [MAX 26.7.0 max.gpu.primitives.id functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/primitives/id.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 GPU index functions max.gpu re-exports](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/_gpu/primitives/id.mojo), pinned at `527d069ee11a`
- [MAX 26.7.0 max.gpu synchronization functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/sync/sync.mojo), pinned at `527d069ee11a`
- [MAX 26.7.0 max.gpu.sync public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/sync/__init__.mojo), pinned at `527d069ee11a`
- [MAX 26.7.0 max.gpu.primitives.warp functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/max/mojo/max/gpu/primitives/warp.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 std.math functions](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/math/math.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 std.math public API](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/math/__init__.mojo), pinned at `527d069ee11a`
- [Mojo 1.2.0 floating-point predicates std.math re-exports](https://github.com/modular/modular/blob/527d069ee11a41ac5320af1f9402db0a66b2b868/Mojo/stdlib/std/utils/numerics.mojo), pinned at `527d069ee11a`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 28/28 | 28/28 |
| control-flow | 47/47 | 47/47 |
| function | 135/135 | 135/135 |
| operator | 42/42 | 42/42 |
| resource | 31/31 | 31/31 |
| stage | 1/1 | 1/1 |
| type | 52/52 | 52/52 |

## Translation pairs

The cells of the translation matrix that translate Mojo straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| Mojo | CUDA | [100.0 %](../pairs/mojo-to-cuda.md) | 237 | 0 | 0 | 0 | compile-only |
| Mojo | GLSL ES | [100.0 %](../pairs/mojo-to-gles.md) | 246 | 0 | 0 | 2 | compile-only |
| Mojo | GLSL | [100.0 %](../pairs/mojo-to-glsl.md) | 249 | 0 | 0 | 0 | yes |
| Mojo | HIP | [100.0 %](../pairs/mojo-to-hip.md) | 239 | 0 | 0 | 0 | compile-only |
| Mojo | HLSL | [100.0 %](../pairs/mojo-to-hlsl.md) | 229 | 0 | 0 | 0 | yes |
| Mojo | Metal | [100.0 %](../pairs/mojo-to-metal.md) | 264 | 0 | 0 | 0 | compile-only |
| Mojo | OpenCL C | [100.0 %](../pairs/mojo-to-opencl.md) | 243 | 0 | 0 | 0 | compile-only |
| Mojo | Rust | [100.0 %](../pairs/mojo-to-rust.md) | 248 | 0 | 0 | 1 | yes |
| Mojo | Slang | [100.0 %](../pairs/mojo-to-slang.md) | 245 | 0 | 0 | 0 | yes |
| Mojo | SPIR-V | [100.0 %](../pairs/mojo-to-spirv.md) | 255 | 0 | 0 | 0 | yes |
| Mojo | WGSL | [100.0 %](../pairs/mojo-to-wgsl.md) | 233 | 0 | 0 | 0 | yes |
| CUDA | Mojo | [100.0 %](../pairs/cuda-to-mojo.md) | 284 | 0 | 0 | 0 | compile-only |
| GLSL ES | Mojo | [100.0 %](../pairs/gles-to-mojo.md) | 240 | 0 | 0 | 2 | compile-only |
| GLSL | Mojo | [100.0 %](../pairs/glsl-to-mojo.md) | 243 | 0 | 0 | 0 | compile-only |
| HIP | Mojo | [100.0 %](../pairs/hip-to-mojo.md) | 287 | 0 | 0 | 0 | compile-only |
| HLSL | Mojo | [100.0 %](../pairs/hlsl-to-mojo.md) | 230 | 0 | 0 | 0 | compile-only |
| Metal | Mojo | [100.0 %](../pairs/metal-to-mojo.md) | 272 | 0 | 0 | 0 | compile-only |
| OpenCL C | Mojo | [100.0 %](../pairs/opencl-to-mojo.md) | 248 | 0 | 0 | 0 | compile-only |
| Rust | Mojo | [100.0 %](../pairs/rust-to-mojo.md) | 265 | 0 | 0 | 1 | compile-only |
| Slang | Mojo | [100.0 %](../pairs/slang-to-mojo.md) | 247 | 0 | 0 | 0 | compile-only |
| SPIR-V | Mojo | [100.0 %](../pairs/spirv-to-mojo.md) | 249 | 0 | 0 | 0 | compile-only |
| WebGL | Mojo | [100.0 %](../pairs/webgl-to-mojo.md) | 171 | 0 | 0 | 0 | compile-only |
| WGSL | Mojo | [100.0 %](../pairs/wgsl-to-mojo.md) | 230 | 0 | 0 | 0 | compile-only |

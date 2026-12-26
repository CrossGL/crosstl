<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# Mojo

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/mojo.rst) describes how CrossTL translates Mojo.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 93.2 % | 313 | 23 | 0 | 0 | compile-only | Mojo 1.2.0 (2016d0cd) |
| input | 94.3 % | 317 | 19 | 0 | 0 | compile-only | Mojo 1.2.0 (2016d0cd) |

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
| function | 112/135 | 120/135 |
| operator | 42/42 | 42/42 |
| resource | 31/31 | 31/31 |
| stage | 1/1 | 1/1 |
| type | 52/52 | 48/52 |

## Translation pairs

The cells of the translation matrix that translate Mojo straight to another language or another language straight to it, measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| Mojo | CUDA | [99.2 %](../pairs/mojo-to-cuda.md) | 234 | 2 | 0 | 0 | compile-only |
| Mojo | GLSL ES | [97.5 %](../pairs/mojo-to-gles.md) | 237 | 6 | 0 | 2 | compile-only |
| Mojo | GLSL | [93.1 %](../pairs/mojo-to-glsl.md) | 229 | 6 | 11 | 0 | yes |
| Mojo | HIP | [99.2 %](../pairs/mojo-to-hip.md) | 236 | 2 | 0 | 0 | compile-only |
| Mojo | HLSL | [92.5 %](../pairs/mojo-to-hlsl.md) | 210 | 6 | 11 | 0 | yes |
| Mojo | Metal | [96.2 %](../pairs/mojo-to-metal.md) | 251 | 6 | 4 | 0 | compile-only |
| Mojo | Rust | [93.5 %](../pairs/mojo-to-rust.md) | 229 | 4 | 12 | 1 | yes |
| Mojo | Slang | [95.5 %](../pairs/mojo-to-slang.md) | 232 | 4 | 7 | 0 | yes |
| Mojo | SPIR-V | [93.7 %](../pairs/mojo-to-spirv.md) | 236 | 4 | 12 | 0 | yes |
| Mojo | WGSL | [93.5 %](../pairs/mojo-to-wgsl.md) | 217 | 4 | 11 | 0 | yes |
| CUDA | Mojo | [100.0 %](../pairs/cuda-to-mojo.md) | 283 | 0 | 0 | 0 | compile-only |
| GLSL ES | Mojo | [100.0 %](../pairs/gles-to-mojo.md) | 239 | 0 | 0 | 2 | compile-only |
| GLSL | Mojo | [100.0 %](../pairs/glsl-to-mojo.md) | 242 | 0 | 0 | 0 | compile-only |
| HIP | Mojo | [100.0 %](../pairs/hip-to-mojo.md) | 286 | 0 | 0 | 0 | compile-only |
| HLSL | Mojo | [99.1 %](../pairs/hlsl-to-mojo.md) | 225 | 2 | 0 | 0 | compile-only |
| Metal | Mojo | [100.0 %](../pairs/metal-to-mojo.md) | 270 | 0 | 0 | 0 | compile-only |
| OpenCL C | Mojo | [100.0 %](../pairs/opencl-to-mojo.md) | 231 | 0 | 0 | 0 | compile-only |
| Rust | Mojo | [100.0 %](../pairs/rust-to-mojo.md) | 264 | 0 | 0 | 1 | compile-only |
| Slang | Mojo | [99.6 %](../pairs/slang-to-mojo.md) | 243 | 1 | 0 | 0 | compile-only |
| SPIR-V | Mojo | [100.0 %](../pairs/spirv-to-mojo.md) | 246 | 0 | 0 | 2 | compile-only |
| WebGL | Mojo | [100.0 %](../pairs/webgl-to-mojo.md) | 171 | 0 | 0 | 0 | compile-only |
| WGSL | Mojo | [100.0 %](../pairs/wgsl-to-mojo.md) | 231 | 0 | 0 | 0 | compile-only |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target mojo) [project.translate.undeclared-function]` (17): `async_copy_arrive`, `cp_async_bulk_commit_group`, `cp_async_bulk_wait_group`, `mbarrier_arrive`, `mbarrier_arrive_expect_tx_relaxed`, `mbarrier_arrive_expect_tx_shared`, `mbarrier_init`, `mbarrier_test_wait`, `mbarrier_try_wait_parity_shared`, `named_barrier`, `named_barrier_arrive`, `s_waitcnt`, `s_waitcnt_barrier`, `scalb`, `schedule_barrier`, `umma_arrive_leader_cta`, `umma_arrive_peer_cta`
- `CrossGL has no spelling for this operation: no CrossGL warp reduction applies a function the kernel passes` (2): `warp.lane_group_reduce`, `warp.reduce`
- `CrossGL has no AMD instruction scheduling groups`: `schedule_group_barrier`
- `CrossGL has no spelling for this operation: CrossGL's compare-and-swap returns the value it found, and compare_exchange returns whether it stored and writes the value it found to its expected argument`: `Atomic.compare_exchange`
- `CrossGL has no spelling for this operation: CrossGL's lane match over the whole warp is CUDA's __match_all_sync, which also returns whether the lanes agree through a pointer`: `warp.match_all`
- `CrossGL has no spelling for this operation: no CrossGL function returns a quotient and a remainder together`: `divmod`

### Input

Refused, by diagnostic:

- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call '<feature>(...)' has no CrossGL form in the importer: it drives a hardware barrier of NVIDIA GPUs that CrossGL does not have (target cgl) [project.translate.mojo-import-unsupported]` (12): `async_copy_arrive`, `cp_async_bulk_commit_group`, `cp_async_bulk_wait_group`, `mbarrier_arrive`, `mbarrier_arrive_expect_tx_relaxed`, `mbarrier_arrive_expect_tx_shared`, `mbarrier_init`, `mbarrier_test_wait`, `mbarrier_try_wait_parity_shared`, `named_barrier_arrive`, `umma_arrive_leader_cta`, `umma_arrive_peer_cta`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call 'sm_id(...)' has no CrossGL form in the importer: CrossGL does not say which processor a block runs on (target cgl) [project.translate.mojo-import-unsupported]`: `sm_id`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call 'scalb(...)' has no CrossGL form in the importer: CrossGL scales by an integer exponent only (target cgl) [project.translate.mojo-import-unsupported]`: `scalb`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the Mojo call 'named_barrier(...)' has no CrossGL form in the importer: it waits for a given number of the block's threads, and a CrossGL barrier waits for all of them (target cgl) [project.translate.mojo-import-unsupported]`: `named_barrier`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'spread4(x).shuffle[N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `call-result-access`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'table[(N - k)].shuffle[N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `constant-vector-array`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'v.shuffle[N, N, N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `swizzle`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo constructs: the parameterized Mojo call '(v * N.N).shuffle[N, N](...)' has no CrossGL form in the importer; the parameterized Mojo call 'v.shuffle[N, N, N, N](...)' has no CrossGL form in the importer; the parameterized Mojo call '(v + N).shuffle[N, N](...)' has no Cr`: `expression-swizzle`

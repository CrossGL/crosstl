<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# WGSL

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/wgsl.rst) describes how CrossTL translates WGSL.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 99.0 % | 407 | 4 | 0 | 1 | 339 on vulkan-lavapipe | naga (30.0.1) |
| input | 99.3 % | 408 | 3 | 0 | 1 | 340 on vulkan-lavapipe | naga (30.0.1) |

## Feature lists

- [Tint's WGSL built-in function definitions](https://github.com/google/dawn/blob/ff7c6960f62d4249f967a78448918eec21705a86/src/tint/lang/wgsl/wgsl.def), pinned at `ff7c6960f62d`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 26/30 | 30/30 |
| control-flow | 56/56 | 56/56 |
| function | 145/145 | 142/145 |
| graphics | 16/16 | 16/16 |
| operator | 48/48 | 48/48 |
| resource | 57/57 | 57/57 |
| stage | 3/3 | 3/3 |
| type | 56/56 | 56/56 |

## Translation pairs

The cells of the translation matrix that translate WGSL straight to another language or another language straight to it, measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| WGSL | CUDA | [96.4 %](../pairs/wgsl-to-cuda.md) | 215 | 8 | 0 | 0 | compile-only |
| WGSL | GLSL ES | [98.1 %](../pairs/wgsl-to-gles.md) | 354 | 7 | 0 | 2 | compile-only |
| WGSL | GLSL | [98.1 %](../pairs/wgsl-to-glsl.md) | 364 | 7 | 0 | 1 | yes |
| WGSL | HIP | [96.5 %](../pairs/wgsl-to-hip.md) | 218 | 8 | 0 | 0 | compile-only |
| WGSL | HLSL | [98.6 %](../pairs/wgsl-to-hlsl.md) | 349 | 2 | 3 | 1 | yes |
| WGSL | Metal | [99.4 %](../pairs/wgsl-to-metal.md) | 351 | 2 | 0 | 1 | compile-only |
| WGSL | Mojo | [89.4 %](../pairs/wgsl-to-mojo.md) | 202 | 21 | 3 | 0 | compile-only |
| WGSL | Rust | [94.6 %](../pairs/wgsl-to-rust.md) | 333 | 19 | 0 | 1 | yes |
| WGSL | Slang | [97.0 %](../pairs/wgsl-to-slang.md) | 356 | 4 | 7 | 1 | yes |
| WGSL | SPIR-V | [98.9 %](../pairs/wgsl-to-spirv.md) | 368 | 4 | 0 | 1 | yes |
| WGSL | WebGL | [100.0 %](../pairs/wgsl-to-webgl.md) | 15 | 0 | 0 | 0 | compile-only |
| CUDA | WGSL | [94.3 %](../pairs/cuda-to-wgsl.md) | 215 | 13 | 0 | 0 | compile-only |
| GLSL ES | WGSL | [98.9 %](../pairs/gles-to-wgsl.md) | 357 | 4 | 0 | 2 | compile-only |
| GLSL | WGSL | [97.9 %](../pairs/glsl-to-wgsl.md) | 365 | 5 | 3 | 1 | yes |
| HIP | WGSL | [93.9 %](../pairs/hip-to-wgsl.md) | 216 | 14 | 0 | 0 | compile-only |
| HLSL | WGSL | [88.1 %](../pairs/hlsl-to-wgsl.md) | 400 | 53 | 1 | 1 | yes |
| Metal | WGSL | [93.1 %](../pairs/metal-to-wgsl.md) | 337 | 25 | 0 | 1 | compile-only |
| Mojo | WGSL | [63.9 %](../pairs/mojo-to-wgsl.md) | 145 | 80 | 2 | 0 | compile-only |
| OpenCL C | WGSL | [84.7 %](../pairs/opencl-to-wgsl.md) | 199 | 33 | 3 | 0 | compile-only |
| Rust | WGSL | [75.8 %](../pairs/rust-to-wgsl.md) | 288 | 69 | 23 | 1 | yes |
| Slang | WGSL | [86.6 %](../pairs/slang-to-wgsl.md) | 331 | 20 | 31 | 1 | yes |
| SPIR-V | WGSL | [99.5 %](../pairs/spirv-to-wgsl.md) | 369 | 2 | 0 | 1 | yes |
| WebGL | WGSL | [100.0 %](../pairs/webgl-to-wgsl.md) | 256 | 0 | 0 | 0 | compile-only |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Refused, by diagnostic:

- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support direct builtin identifier(s) in helper function builtin_value: <feature>; pass builtin values through entry-point parameters instead` (4): `num-subgroups-in-helper`, `subgroup-id-in-helper`, `subgroup-invocation-id-in-helper`, `subgroup-size-in-helper`

Untested, by reason:

- `the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

### Input

Refused, by diagnostic:

- `project.translate.wgsl-import-unsupported: WgslImportError: WGSL input: <feature> is not supported (WGSL line N) (target cgl) [project.translate.wgsl-import-unsupported]` (3): `atomicCompareExchangeWeak`, `frexp`, `modf`

Untested, by reason:

- `the probe itself is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroupElect`

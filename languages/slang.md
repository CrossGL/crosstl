<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# Slang

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/slang.rst) describes how CrossTL translates Slang.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 97.9 % | 698 | 15 | 0 | 9 | 490 on vulkan-lavapipe | slangc (2026.20) |
| input | 98.5 % | 702 | 11 | 0 | 9 | 492 on vulkan-lavapipe | slangc (2026.20) |

## Feature lists

- [Slang v2026.20 core module: HLSL-compatible built-in functions](https://github.com/shader-slang/slang/blob/d9ede2dd5836afc0e9586da18d9236b171d0faa8/source/slang/hlsl.meta.slang), pinned at `d9ede2dd5836`
- [Slang v2026.20 core module: core built-in functions](https://github.com/shader-slang/slang/blob/d9ede2dd5836afc0e9586da18d9236b171d0faa8/source/slang/core.meta.slang), pinned at `d9ede2dd5836`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 37/37 | 37/37 |
| control-flow | 62/62 | 62/62 |
| function | 329/343 | 333/343 |
| graphics | 66/67 | 66/67 |
| operator | 51/51 | 51/51 |
| resource | 69/69 | 69/69 |
| stage | 14/14 | 14/14 |
| type | 70/70 | 70/70 |

## Translation pairs

The cells of the translation matrix that translate Slang straight to another language or another language straight to it, measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| Slang | CUDA | [99.6 %](../pairs/slang-to-cuda.md) | 267 | 1 | 0 | 0 | compile-only |
| Slang | GLSL ES | [99.2 %](../pairs/slang-to-gles.md) | 467 | 4 | 0 | 7 | compile-only |
| Slang | GLSL | [99.2 %](../pairs/slang-to-glsl.md) | 517 | 3 | 1 | 0 | yes |
| Slang | HIP | [99.3 %](../pairs/slang-to-hip.md) | 268 | 2 | 0 | 0 | compile-only |
| Slang | HLSL | [99.1 %](../pairs/slang-to-hlsl.md) | 538 | 5 | 0 | 0 | yes |
| Slang | Metal | [99.3 %](../pairs/slang-to-metal.md) | 441 | 3 | 0 | 0 | compile-only |
| Slang | Mojo | [99.6 %](../pairs/slang-to-mojo.md) | 243 | 1 | 0 | 0 | compile-only |
| Slang | Rust | [97.7 %](../pairs/slang-to-rust.md) | 458 | 9 | 2 | 0 | yes |
| Slang | SPIR-V | [99.2 %](../pairs/slang-to-spirv.md) | 498 | 3 | 1 | 0 | yes |
| Slang | WebGL | [94.1 %](../pairs/slang-to-webgl.md) | 16 | 1 | 0 | 0 | compile-only |
| Slang | WGSL | [99.2 %](../pairs/slang-to-wgsl.md) | 385 | 2 | 1 | 1 | yes |
| CUDA | Slang | [100.0 %](../pairs/cuda-to-slang.md) | 299 | 0 | 0 | 0 | yes |
| GLSL ES | Slang | [100.0 %](../pairs/gles-to-slang.md) | 452 | 0 | 0 | 7 | compile-only |
| GLSL | Slang | [99.4 %](../pairs/glsl-to-slang.md) | 502 | 3 | 0 | 0 | yes |
| HIP | Slang | [100.0 %](../pairs/hip-to-slang.md) | 300 | 0 | 0 | 0 | yes |
| HLSL | Slang | [99.8 %](../pairs/hlsl-to-slang.md) | 530 | 1 | 0 | 0 | yes |
| Metal | Slang | [99.5 %](../pairs/metal-to-slang.md) | 439 | 1 | 1 | 0 | yes |
| Mojo | Slang | [95.5 %](../pairs/mojo-to-slang.md) | 232 | 4 | 7 | 0 | yes |
| OpenCL C | Slang | [99.6 %](../pairs/opencl-to-slang.md) | 267 | 1 | 0 | 0 | yes |
| Rust | Slang | [99.0 %](../pairs/rust-to-slang.md) | 481 | 4 | 1 | 0 | yes |
| SPIR-V | Slang | [99.6 %](../pairs/spirv-to-slang.md) | 485 | 2 | 0 | 0 | yes |
| WebGL | Slang | [100.0 %](../pairs/webgl-to-slang.md) | 267 | 0 | 0 | 0 | compile-only |
| WGSL | Slang | [100.0 %](../pairs/wgsl-to-slang.md) | 373 | 0 | 0 | 1 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]` (12): `InterlockedAddF16Emulated`, `InterlockedAddF16x2`, `defaultGetDescriptorFromHandle`, `getDescriptorFromDescriptorHeapEXT`, `getDescriptorFromDynamicResourceHeap`, `getDescriptorFromExplicitHeapIndex`, `getStringHash`, `loadAligned`, `makeTuple`, `nonuniform`, `storeAligned`, `usesNativeSpirvDescriptorHandle`
- `project.translate.slang-refused: SlangRefusal: Slang geometry stage must declare at most one stream output parameter`: `geometry-streams`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'Tuple' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]`: `concat`
- `project.translate.workgroup-uniform-load-unsupported: WorkgroupUniformLoadError: workgroupUniformLoad: '<probe>' is not a shared variable declared at program or stage scope for slang (target slang) [project.translate.workgroup-uniform-load-unsupported]`: `workgroupUniformLoad`

Untested, by reason:

- `needs the OptiX SDK headers, which the CUDA toolkit does not include` (8): `GetInstanceTraversable`, `GetTransformListHandle`, `GetTransformListSize`, `GetTraversableChild`, `GetTraversableInstanceId`, `GetTraversableObjectToWorld`, `GetTraversableTransformType`, `GetTraversableWorldToObject`
- `the probe itself is rejected: error: slangc exited with status -11 and no message`: `createDynamicObject`

### Input

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target slang) [project.translate.undeclared-function]` (5): `concat`, `defaultGetDescriptorFromHandle`, `getDescriptorFromDescriptorHeapEXT`, `getDescriptorFromDynamicResourceHeap`, `getDescriptorFromExplicitHeapIndex`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang <feature> has no CrossGL atomic operation (target cgl) [project.translate.slang-import-unsupported]` (2): `InterlockedAddF16Emulated`, `InterlockedAddF16x2`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang InterlockedCompareStoreFloatBitwise needs a float location (target cgl) [project.translate.slang-import-unsupported]`: `InterlockedCompareStoreFloatBitwise`
- `project.translate.slang-import-unsupported: SlangImportRefused: CrossGL cannot represent N Slang construct: Slang's abort is ending the whole dispatch with a message, which CrossGL cannot express (target cgl) [project.translate.slang-import-unsupported]`: `abort`
- `project.translate.slang-refused: SlangRefusal: Slang geometry stage must declare at most one stream output parameter`: `geometry-streams`
- `project.translate.workgroup-uniform-load-unsupported: WorkgroupUniformLoadError: workgroupUniformLoad: '<probe>' is not a shared variable declared at program or stage scope for slang (target slang) [project.translate.workgroup-uniform-load-unsupported]`: `workgroupUniformLoad`

Untested, by reason:

- `needs the OptiX SDK headers, which the CUDA toolkit does not include` (8): `GetInstanceTraversable`, `GetTransformListHandle`, `GetTransformListSize`, `GetTraversableChild`, `GetTraversableInstanceId`, `GetTraversableObjectToWorld`, `GetTraversableTransformType`, `GetTraversableWorldToObject`
- `the probe itself is rejected: error: slangc exited with status -11 and no message`: `createDynamicObject`

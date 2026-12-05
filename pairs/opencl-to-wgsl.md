# CrossTL translation matrix: OpenCL C to WGSL

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature WGSL has too straight to WGSL, and naga checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 84.7 %: 199 supported, 33 refused, 3 wrong, 0 untested.

## Gaps

<details>
<summary>36 gaps: 33 refused, 3 wrong</summary>

Wrong, by cause:

- `the type of 'lt' is expected to be 'vec2<i32>', but got 'vec2<bool>'` (2): `integer-vector-comparison`, `vector-comparison`
- `the type of 'z' is expected to be 'vec2<i32>', but got 'vec2<bool>'`: `vector-conversion`

Refused, by diagnostic:

- `project.translate.wgsl-pointer-type-unsupported: WGSLPointerTypeUnsupportedError: WGSL target cannot represent CrossGL pointer type 'ptr<f32>': the spelling carries no address space, and WGSL pointers must name one (ptr<address-space, T>) (target wgsl) [project.translate.wgsl-pointer-type-unsupported]` (8): `buffer-element-argument`, `inout-argument-lvalues`, `inout-parameter`, `out-parameter`, `out-parameter-forwarding`, `pointer-local`, `shared-memory-in-helper`, `void-return`
- `project.translate.wgsl-fixed-sampler-state-unsupported: FixedSamplerStateUnsupportedError: fixed sampler state sampler(...) cannot be expressed for wgsl: wgsl has no shader-declared sampler state (target wgsl) [project.translate.wgsl-fixed-sampler-state-unsupported]` (7): `sampled-texture`, `shared-sampler`, `texture-1d`, `texture-2d-array`, `texture-3d`, `texture-argument`, `texture-in-helper`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target requires storage image resource img to declare a representable image format such as layout(rgba8) or @rgba8` (7): `integer-storage-image`, `read-write-image`, `storage-image`, `storage-image-1d`, `storage-image-3d`, `storage-image-array`, `unorm-storage-image`
- `project.translate.wgsl-pointer-type-unsupported: WGSLPointerTypeUnsupportedError: WGSL target cannot represent CrossGL pointer type 'ptr<i32>': the spelling carries no address space, and WGSL pointers must name one (ptr<address-space, T>) (target wgsl) [project.translate.wgsl-pointer-type-unsupported]` (4): `buffer-in-helper`, `conditional-side-effect`, `indexed-compound-assignment`, `loop-condition-call`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support direct builtin identifier(s) in helper function builtin_value: <feature>; pass builtin values through entry-point parameters instead` (3): `num-subgroups-in-helper`, `subgroup-id-in-helper`, `subgroup-invocation-id-in-helper`
- `project.translate.wgsl-foreign-builtin-call: WGSLForeignBuiltinCallError: WGSL target cannot lower the call to <feature>(): <feature> is a built-in function of another language, and WGSL declares no built-in function of that name (target wgsl) [project.translate.wgsl-foreign-builtin-call]` (2): `atomic_load`, `atomic_store`
- `project.translate.wgsl-pointer-type-unsupported: WGSLPointerTypeUnsupportedError: WGSL target cannot represent CrossGL pointer type 'ptr<Pair>': the spelling carries no address space, and WGSL pointers must name one (ptr<address-space, T>) (target wgsl) [project.translate.wgsl-pointer-type-unsupported]`: `aggregate-inout-parameter`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support direct builtin identifier(s) in helper function builtin_value: gl_SubgroupID, gl_SubgroupSize; pass builtin values through entry-point parameters instead`: `subgroup-size-in-helper`

</details>

# CrossTL translation matrix: Metal to WGSL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature WGSL has too straight to WGSL, and naga checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 93.1 %: 337 supported, 25 refused, 0 wrong, 1 untested.

## Gaps

<details>
<summary>25 gaps: 25 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.wgsl-foreign-builtin-call: WGSLForeignBuiltinCallError: WGSL target cannot lower the call to atomicThreadFence(): atomicThreadFence is a built-in function of another language, and WGSL declares no built-in function of that name (target wgsl) [project.translate.wgsl-foreign-builtin-call]` (7): `atomic_exchange`, `atomic_fetch_add`, `atomic_fetch_and`, `atomic_fetch_or`, `atomic_fetch_xor`, `atomic_load`, `atomic_store`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target requires storage image resource img to declare a representable image format such as layout(rgba8) or @rgba8` (7): `integer-storage-image`, `read-write-image`, `storage-image`, `storage-image-1d`, `storage-image-3d`, `storage-image-array`, `unorm-storage-image`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target only supports pointer types for buffer/storage resources and helper parameters` (6): `buffer-in-helper`, `buffer-row-major-array`, `buffer-row-major-matrix`, `buffer-row-major-non-square`, `matrix-buffer`, `shared-memory-in-helper`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target splits the layer out of the textureLod() coordinate of an array texture, which reads the coordinate twice; assign the coordinate to a local variable first` (2): `texture-2d-array`, `texture-cube-array`
- `project.translate.wgsl-foreign-builtin-call: WGSLForeignBuiltinCallError: WGSL target cannot lower the call to fabs(): fabs is a built-in function of another language, and WGSL declares no built-in function of that name (target wgsl) [project.translate.wgsl-foreign-builtin-call]`: `fabs`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot pass a part of '<probe>' to inout parameter x of grow: the argument is not a whole local variable, and a ptr<function, T> argument must be a whole function-scope variable (WGSL N.N.N); copy it into a local variable around the call`: `buffer-element-argument`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot take the address of '<probe>' for pointer local 'p': WGSL takes the address only of a variable, and '<probe>' is a let value, a parameter, a constant, a uniform or a resource handle`: `pointer-local`

</details>

<details>
<summary>1 untested: function 1</summary>

- `the target's own probe is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `simd_is_first`

</details>

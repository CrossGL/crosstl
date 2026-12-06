# CrossTL translation matrix: Metal to Slang

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Metal probe whose feature Slang has too straight to Slang, and slangc checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 95.9 %: 417 supported, 17 refused, 1 wrong, 0 untested.

## Gaps

<details>
<summary>18 gaps: 17 refused, 1 wrong</summary>

Wrong, by cause:

- `the translation loses Decoration.Patch`: `tessellation-patch-input`

Refused, by diagnostic:

- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang has no system value for the built-in @<feature>; it would become a user varying, not the built-in (target slang) [project.translate.slang-lowering-unsupported]` (4): `num-subgroups`, `num-subgroups-in-helper`, `subgroup-id`, `subgroup-id-in-helper`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: call to atomicCompareExchangeWeak: atomicCompareExchangeWeak is a built-in function of another language, and Slang declares no function of that name (target slang) [project.translate.slang-lowering-unsupported]` (2): `atomic_compare_exchange_weak`, `atomic_compare_exchange_weak_explicit`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'CrossGLMetalVectorIndex_vec2_add_assign_resource_r_index.data' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); Slang structured buffer: buffer_load requires StructuredBuffer o` (2): `buffer-row-major-matrix`, `buffer-row-major-non-square`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang structure resource member 'Slot.tex': the generator writes the member as one global resource, so an element of an array or buffer of these structures has no resource of its own (target slang) [project.translate.slang-lowering-unsupported]`: `unsized-array-of-textures`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: pointer declaration: 'probe.p' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)") (target slang) [project.translate.slang-lowering-unsupported]`: `pointer-local`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: resource parameter '<probe>' is coherent: slangc allows no coherent or volatile parameter (E31201), so its accesses would lose that behaviour (target slang) [project.translate.slang-lowering-unsupported]`: `coherent-buffer`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'CrossGLMetalVectorIndex_vec2_add_assign_resource_index.data' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); Slang structured buffer: buffer_load requires StructuredBuffer or`: `matrix-buffer`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'CrossGLMetalVectorIndex_vec2_add_assign_resource_r_index_index.data' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); Slang structured buffer: buffer_load requires StructuredBu`: `buffer-row-major-array`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'fetch.iin' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); pointer declaration: 'put.outp' points into device memory, and a bound Slang buffer has no device address (Slang Use`: `buffer-in-helper`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'probe.p' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); pointer declaration: 'probe.q' points into device memory, and a bound Slang buffer has no device address (Slang User's`: `pointer-arithmetic`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'stash.tile' points into threadgroup memory, and Slang's & of groupshared memory gives a device pointer (Slang User's Guide, "Pointers (limited)"); pointer declaration: 'exchange.tile' points into threadgroup memory, and Slang's & of groupshared`: `shared-memory-in-helper`
- `project.translate.slang-refused: SlangRefusal: Unsupported gl_BaseVertex stage parameter semantic for Slang codegen; expected int type`: `base-vertex`

</details>

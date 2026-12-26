# CrossTL translation matrix: Rust to Metal

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature Metal has too straight to Metal, and metal checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 98.3 %: 416 supported, 4 refused, 3 wrong, 2 untested.

## Gaps

<details>
<summary>7 gaps: 4 refused, 3 wrong</summary>

Wrong, by cause:

- `'sample_mask' attribute cannot be applied to types`: `sample-mask`
- `type 'int' is not valid for attribute 'stencil'`: `stencil-export`
- `the translation loses Decoration.Invariant`: `invariant-position`

Refused, by diagnostic:

- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: inline assembly 'asm!' is written for one instruction set, and CrossGL has no inline assembly (target cgl) [project.translate.rust-import-unsupported]` (2): `texel-buffer`, `texture-1d-array`
- `project.translate.metal-ast-node-unlowered: GeneratedAstTextError: the metal emitter has no lowering for an AST node and printed it instead of metal code: ConstructorNode(constructor_type=NamedType(name=Couple, generic_args=[]), arguments=N); (target metal) [project.translate.metal-ast-node-unlowered]`: `type-alias`
- `project.translate.metal-stage-varying-link-unsupported: MetalVaryingLinkError: stage varying 'clip': a Metal [[clip_distance]] member is a float or a float array, not 'None' (target metal) [project.translate.metal-stage-varying-link-unsupported]`: `clip-distance`

</details>

<details>
<summary>2 untested: function 2</summary>

- `untested in the rust input row: the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `untested in the rust input row: the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`

</details>

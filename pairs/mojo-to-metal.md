# CrossTL translation matrix: Mojo to Metal

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Mojo probe whose feature Metal has too straight to Metal, and metal checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.2 %: 251 supported, 6 refused, 4 wrong, 0 untested.

## Gaps

<details>
<summary>10 gaps: 6 refused, 4 wrong</summary>

Wrong, by cause:

- `the translation loses BuiltIn.LocalInvocationIndex` (2): `local-invocation-index`, `local-invocation-index-in-helper`
- `the translation loses BuiltIn.NumSubgroups` (2): `num-subgroups`, `num-subgroups-in-helper`

Refused, by diagnostic:

- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N construct: local declaration: the type of 'a' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `atomic-add`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N constructs: local declaration: the type of 'a' is not written and cannot be inferred from its initializer; local declaration: the type of 'b' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `atomic-min-max`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'spread4(x).shuffle[N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `call-result-access`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'table[(N - k)].shuffle[N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `constant-vector-array`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo construct: the parameterized Mojo call 'v.shuffle[N, N, N, N](...)' has no CrossGL form in the importer (target cgl) [project.translate.mojo-import-unsupported]`: `swizzle`
- `project.translate.mojo-import-unsupported: MojoImportRefused: CrossGL cannot represent N Mojo constructs: the parameterized Mojo call '(v * N.N).shuffle[N, N](...)' has no CrossGL form in the importer; the parameterized Mojo call 'v.shuffle[N, N, N, N](...)' has no CrossGL form in the importer; the parameterized Mojo call '(v + N).shuffle[N, N](...)' has no Cr`: `expression-swizzle`

</details>

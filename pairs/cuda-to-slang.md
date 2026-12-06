# CrossTL translation matrix: CUDA to Slang

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native CUDA probe whose feature Slang has too straight to Slang, and slangc checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 90.8 %: 266 supported, 27 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>27 gaps: 27 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang <feature>: slangc writes <feature> for SPIR-V as the GLSL.std.N instruction, which takes N- and N-bit floating-point operands only, so a binary64 operand does not compile (target slang) [project.translate.slang-lowering-unsupported]` (15): `acos`, `acosh`, `asin`, `asinh`, `atan`, `atan2`, `atanh`, `cosh`, `exp`, `log`, `log2`, `pow`, `sinh`, `tan`, `tanh`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: Slang <feature>: lowered to WorkgroupSize() only in a compute entry point, not in a helper function (target slang) [project.translate.slang-lowering-unsupported]` (5): `local-invocation-index-in-helper`, `num-subgroups-in-helper`, `subgroup-id-in-helper`, `subgroup-invocation-id-in-helper`, `workgroup-size-in-helper`
- `project.translate.rule-inexpressible: RuleInexpressibleError: __cgl_libm_sin on a N-bit floating-point operand has no helper for slang: the helper takes binary32 values only (target slang) [project.translate.rule-inexpressible]` (2): `sin`, `sincos`
- `project.translate.rule-inexpressible: RuleInexpressibleError: __cgl_libm_cos on a N-bit floating-point operand has no helper for slang: the helper takes binary32 values only (target slang) [project.translate.rule-inexpressible]`: `cos`
- `project.translate.rule-inexpressible: RuleInexpressibleError: __cgl_round_away on a N-bit floating-point operand has no helper for slang: the helper takes binary32 values only (target slang) [project.translate.rule-inexpressible]`: `round`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N construct: pointer declaration: 'probe.p' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)") (target slang) [project.translate.slang-lowering-unsupported]`: `pointer-local`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'fetch.iin' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); pointer declaration: 'put.outp' points into device memory, and a bound Slang buffer has no device address (Slang Use`: `buffer-in-helper`
- `project.translate.slang-lowering-unsupported: SlangLoweringRefused: Slang cannot lower N constructs: pointer declaration: 'probe.p' points into device memory, and a bound Slang buffer has no device address (Slang User's Guide, "Pointers (limited)"); pointer declaration: 'probe.q' points into device memory, and a bound Slang buffer has no device address (Slang User's`: `pointer-arithmetic`

</details>

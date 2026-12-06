# CrossTL translation matrix: Rust to WGSL

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature WGSL has too straight to WGSL, and naga checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 75.8 %: 288 supported, 69 refused, 23 wrong, 1 untested.

## Gaps

<details>
<summary>92 gaps: 69 refused, 23 wrong</summary>

Wrong, by cause:

- `expected ';', found ":"` (12): `f16_to_f32`, `f16x2_to_vec2`, `f32_to_f16`, `u16x2_to_vec2_snorm`, `u16x2_to_vec2_unorm`, `u8x4_to_vec4_snorm`, `u8x4_to_vec4_unorm`, `vec2_to_f16x2`, `vec2_to_u16x2_snorm`, `vec2_to_u16x2_unorm`, `vec4_to_u8x4_snorm`, `vec4_to_u8x4_unorm`
- `expected ';', found "("` (4): `Float::cbrt`, `Image::fetch_with(lod)`, `Image::sample_depth_reference_with(bias)`, `Vec2::to_angle`
- `Entry point compute_main at Compute is invalid` (2): `aggregate-equality`, `bool-vector-logic`
- `expected ')', found ":"`: `matrix-array`
- `redefinition of 't'`: `sibling-redeclaration`
- `the type of 't' is expected to be 'array<f32, 4>', but got 'array<{AbstractFloat}, 1>'`: `constant-array-size`
- `wrong type passed as argument #N to 'abs'`: `Mat4::abs`
- `the translation loses Decoration.Invariant`: `invariant-position`

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target wgsl) [project.translate.undeclared-function]` (21): `subgroup_all`, `subgroup_and`, `subgroup_any`, `subgroup_ballot`, `subgroup_broadcast_first`, `subgroup_exclusive_f_add`, `subgroup_exclusive_f_mul`, `subgroup_f_add`, `subgroup_f_max`, `subgroup_f_min`, `subgroup_f_mul`, `subgroup_inclusive_f_add`, `subgroup_inclusive_f_mul`, `subgroup_or`, `subgroup_quad_broadcast`, `subgroup_quad_swap`, `subgroup_shuffle`, `subgroup_shuffle_down`, `subgroup_shuffle_up`, `subgroup_shuffle_xor`, `subgroup_xor`
- `project.translate.crossgl-function-body-parse-failed: CrossGLFunctionBodyParseError: CrossGL could not parse the body of function '<probe>' at AS 'as': Expected RBRACE, got AS 'as'` (10): `atomic_and`, `atomic_exchange`, `atomic_i_add`, `atomic_i_sub`, `atomic_load`, `atomic_or`, `atomic_s_max`, `atomic_s_min`, `atomic_store`, `atomic_xor`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable b declared as void` (4): `bool-vector-conversion`, `nested-unary`, `unsigned-negation`, `unsigned-wraparound`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable c declared as void` (3): `integer-vector-arithmetic`, `uniform-bool-vector`, `unsigned-vector-arithmetic`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable p declared as void` (3): `bool-bitwise`, `bool-conversion`, `boolean-logic`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier 'acc' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target wgsl) [project.translate.undeclared-identifier]` (2): `switch-case-scope`, `switch-default-position`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable lt declared as void` (2): `integer-vector-comparison`, `vector-comparison`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target does not support CrossGL texture function textureCompareGrad yet` (2): `Image::sample_depth_reference_by_gradient`, `Image::sample_depth_reference_with(grad)`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target requires textureCompareLod() explicit sampler operand to be a comparison_sampler` (2): `Image::sample_depth_reference_by_lod`, `Image::sample_depth_reference_with(lod)`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_ClipDistance on parameter 'clip' of '<probe>' is not a vertex input in GLSL; GLSL declares gl_ClipDistance as an input of fragment, geometry, tessellation_control, tessellation_evaluation and an output of geometry, mesh, tessellation_control, tessellation_evaluation, vertex (GLSL N.N section N.N)`: `clip-distance`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_FragDepth on parameter 'depth' of '<probe>' is not a fragment input in GLSL; GLSL declares gl_FragDepth as an output of fragment (GLSL N.N section N.N) (target wgsl) [project.translate.builtin-value-unsupported]`: `fragment-depth`
- `project.translate.crossgl-syntax-error: CrossGLSyntaxError: Expected a structure name after 'struct', got VAR 'var'`: `reserved-type-name`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: workgroup memory '<probe>' passed to 'exchange': CrossGL passes it as an inout copy, which neither sees nor keeps the other invocations' writes (target cgl) [project.translate.rust-import-unsupported]`: `shared-memory-in-helper`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier '<probe>' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target wgsl) [project.translate.undeclared-identifier]`: `unsigned-switch`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier 'output' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target wgsl) [project.translate.undeclared-identifier]`: `reserved-global-name`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier 'x' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target wgsl) [project.translate.undeclared-identifier]`: `deferred-initialization`
- `project.translate.wgsl-foreign-builtin-call: WGSLForeignBuiltinCallError: WGSL target cannot lower the call to lambda(): lambda is a built-in function of another language, and WGSL declares no built-in function of that name (target wgsl) [project.translate.wgsl-foreign-builtin-call]`: `condition-assignment`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable arr declared as void`: `expression-swizzle`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable b0 declared as void`: `uniform-bool`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable either declared as void`: `bool-array`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable h declared as void`: `vector-conversion`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable j declared as void`: `unsigned-countdown`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable l declared as void`: `vector-shift`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable r declared as void`: `operator-precedence`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot infer a concrete type for local variable s declared as void`: `signed-division`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target cannot pass a part of '<probe>' to inout parameter x of grow: the argument is not a whole local variable, and a ptr<function, T> argument must be a whole function-scope variable (WGSL N.N.N); copy it into a local variable around the call`: `buffer-element-argument`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target requires textureCompare() explicit sampler operand to be a comparison_sampler`: `Image::sample_depth_reference`
- `project.translate.wgsl-refused: WGSLRefusal: WGSL target supports texelFetch() calls with exactly N arguments; got N for texelFetch`: `Image::fetch`
- `project.translate.wgsl-unsized-array-unsupported: UnsizedArrayUnsupportedError: unsized array '<probe>' is a parameter: only a storage buffer's last member or an array of resources may omit its element count (HLSL allows unsized arrays only for resources, MSL array bounds are constant expressions, and GLSL and WGSL allow runtime-sized arrays only as the last member of a storage blo`: `buffer-in-helper`

</details>

<details>
<summary>1 untested: function 1</summary>

- `the target's own probe is rejected: error: no definition in scope for identifier: 'subgroupElect'`: `subgroup_elect`

</details>

# CrossTL translation matrix: Rust to Metal

Measured on commit [`64a3344`](https://github.com/CrossGL/crosstl/commit/64a3344f892bb9aebe898d1a7e33bbffa62a3914) at 2026-12-05T10:29:45Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native Rust probe whose feature Metal has too straight to Metal, and metal checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 75.5 %: 314 supported, 74 refused, 28 wrong, 2 untested.

## Gaps

<details>
<summary>102 gaps: 74 refused, 28 wrong</summary>

Wrong, by cause:

- `use of undeclared identifier 'spirv_std'` (8): `u16x2_to_vec2_snorm`, `u16x2_to_vec2_unorm`, `u8x4_to_vec4_snorm`, `u8x4_to_vec4_unorm`, `vec2_to_u16x2_snorm`, `vec2_to_u16x2_unorm`, `vec4_to_u8x4_snorm`, `vec4_to_u8x4_unorm`
- `invalid type 'thread Payload' for input declaration in a object function` (4): `task`, `task-local-invocation-index`, `task-payload-array`, `task-workgroup-id`
- `use of undeclared identifier 'Mat4'` (2): `Mat4::from_rotation_x`, `Mat4::from_rotation_z`
- `value of type 'bool2' (vector of N 'bool' values) is not contextually convertible to 'bool'` (2): `aggregate-equality`, `bool-vector-logic`
- `illegal vector component name 'p'`: `Vec4::project`
- `illegal vector component name 't'`: `Vec2::to_angle`
- `member reference base type 'thread float' is not a structure or union`: `Float::cbrt`
- `no matching function for call to 'abs'`: `Mat4::abs`
- `no member named 'index' in 'metal::array<metal::texture2d<float, metal::access::sample, metal::memory_coherence_threadgroup>, N>'`: `unsized-array-of-textures`
- `redefinition of 't' with a different type: 'thread float' vs 'thread int'`: `sibling-redeclaration`
- `use of undeclared identifier 'Mat2'`: `matrix-array`
- `use of undeclared identifier 'Mat3'`: `Mat3::from_angle`
- `use of undeclared identifier 'Vec2'`: `Vec2::from_angle`
- `the translation loses BuiltIn.InstanceIndex`: `instance-index`
- `the translation loses Decoration.Invariant`: `invariant-position`
- `the translation loses Decoration.Location`: `multiple-render-targets`

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target metal) [project.translate.undeclared-function]` (22): `subgroup_all`, `subgroup_and`, `subgroup_any`, `subgroup_broadcast`, `subgroup_broadcast_const`, `subgroup_broadcast_first`, `subgroup_elect`, `subgroup_exclusive_f_add`, `subgroup_exclusive_f_mul`, `subgroup_f_add`, `subgroup_f_max`, `subgroup_f_min`, `subgroup_f_mul`, `subgroup_inclusive_f_add`, `subgroup_inclusive_f_mul`, `subgroup_or`, `subgroup_quad_broadcast`, `subgroup_shuffle`, `subgroup_shuffle_down`, `subgroup_shuffle_up`, `subgroup_shuffle_xor`, `subgroup_xor`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @<feature> on parameter 'positions' of '<probe>' is not a mesh input in GLSL; GLSL declares <feature> as an input of fragment, geometry, tessellation_control, tessellation_evaluation, vertex and an output of geometry, mesh, tessellation_control, tessellation_evaluation, vertex (GLSL N.N section N.` (10): `mesh-cull-primitive`, `mesh-layer`, `mesh-local-invocation-index`, `mesh-output-lines`, `mesh-output-points`, `mesh-per-primitive-output`, `mesh-primitive-id`, `mesh-task-payload`, `mesh-viewport-index`, `mesh-workgroup-id`
- `project.translate.crossgl-function-body-parse-failed: CrossGLFunctionBodyParseError: CrossGL could not parse the body of function '<probe>' at AS 'as': Expected RBRACE, got AS 'as'` (10): `atomic_and`, `atomic_compare_exchange`, `atomic_exchange`, `atomic_i_add`, `atomic_load`, `atomic_or`, `atomic_store`, `atomic_u_max`, `atomic_u_min`, `atomic_xor`
- `project.translate.metal-refused: MetalRefusal: Metal fragment stage <feature> parameter is output-only; use <feature> or sample_mask for coverage-mask input` (2): `sample-mask`, `sample-mask-input`
- `project.translate.metal-tuple-field: TupleFieldUnsupportedError: tuple field access '.N' is not supported: no metal lowering exists for tuple values (target metal) [project.translate.metal-tuple-field]` (2): `Float::sin_cos`, `Vec3::sin_cos`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: inline assembly 'asm!' is written for one instruction set, and CrossGL has no inline assembly (target cgl) [project.translate.rust-import-unsupported]` (2): `texel-buffer`, `texture-1d-array`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier 'acc' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target metal) [project.translate.undeclared-identifier]` (2): `switch-case-scope`, `switch-default-position`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_ClipDistance on parameter 'clip' of '<probe>' is not a vertex input in GLSL; GLSL declares gl_ClipDistance as an input of fragment, geometry, tessellation_control, tessellation_evaluation and an output of geometry, mesh, tessellation_control, tessellation_evaluation, vertex (GLSL N.N section N.N)`: `clip-distance`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_FragDepth on parameter 'depth' of '<probe>' is not a fragment input in GLSL; GLSL declares gl_FragDepth as an output of fragment (GLSL N.N section N.N) (target metal) [project.translate.builtin-value-unsupported]`: `fragment-depth`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_Position on parameter 'positions' of '<probe>' is not a mesh input in GLSL; GLSL declares gl_Position as an input of fragment, geometry, tessellation_control, tessellation_evaluation, vertex and an output of geometry, mesh, tessellation_control, tessellation_evaluation, vertex (GLSL N.N section N.`: `mesh`
- `project.translate.builtin-value-unsupported: BuiltinValueUnsupportedError: @gl_PointSize on parameter 'size' of '<probe>' is not a vertex input in GLSL; GLSL declares gl_PointSize as an input of fragment, geometry, tessellation_control, tessellation_evaluation and an output of geometry, mesh, tessellation_control, tessellation_evaluation, vertex (GLSL N.N section N.N) (targe`: `point-size`
- `project.translate.crossgl-syntax-error: CrossGLSyntaxError: Expected a structure name after 'struct', got VAR 'var'`: `reserved-type-name`
- `project.translate.metal-ast-node-unlowered: GeneratedAstTextError: the metal emitter has no lowering for an AST node and printed it instead of metal code: ConstructorNode(constructor_type=NamedType(name=Couple, generic_args=[]), arguments=N); (target metal) [project.translate.metal-ast-node-unlowered]`: `type-alias`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N construct: local declaration: the type of 'arr' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `expression-swizzle`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N construct: local declaration: the type of 'b' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `unsigned-wraparound`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N construct: local declaration: the type of 'g' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `bool-vector-conversion`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N construct: local declaration: the type of 'm' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `enum-constant`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N construct: local declaration: the type of 'w' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `vector-conversion`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N constructs: identifier '{ auto _rust_expr_value_0; k += N; _rust_expr_value_0 =((k - N) < lim); return _rust_expr_value_0; }' has no Metal spelling: it is not an identifier Metal leaves to programs; identifier '{ auto _rust_expr_value_1; j += N; _rust_expr_value_1 =(j > N); retu`: `condition-assignment`
- `project.translate.metal-lowering-unsupported: MetalLoweringRefused: Metal cannot lower N constructs: local declaration: the type of 'b' is not written and cannot be inferred from its initializer; local declaration: the type of 'c' is not written and cannot be inferred from its initializer (target metal) [project.translate.metal-lowering-unsupported]`: `unsigned-negation`
- `project.translate.metal-unsized-array-unsupported: UnsizedArrayUnsupportedError: unsized array '<probe>' is a parameter: only a storage buffer's last member or an array of resources may omit its element count (HLSL allows unsized arrays only for resources, MSL array bounds are constant expressions, and GLSL and WGSL allow runtime-sized arrays only as the last member of a storage blo`: `buffer-in-helper`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: #[spirv(fragment(depth_greater))] on '<probe>': the execution mode has no CrossGL spelling in the Rust importer (target cgl) [project.translate.rust-import-unsupported]`: `conservative-depth`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: #[spirv(fragment(stencil_ref_replacing_ext))] on '<probe>': the execution mode has no CrossGL spelling in the Rust importer (target cgl) [project.translate.rust-import-unsupported]`: `stencil-export`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: workgroup memory '<probe>' passed to 'exchange': CrossGL passes it as an inout copy, which neither sees nor keeps the other invocations' writes (target cgl) [project.translate.rust-import-unsupported]`: `shared-memory-in-helper`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust constructs: #[spirv(tessellation_evaluation(quads))] on '<probe>': the execution mode has no CrossGL spelling in the Rust importer; #[spirv(tessellation_evaluation(spacing_equal))] on '<probe>': the execution mode has no CrossGL spelling in the Rust importer; #[spirv(tessel`: `tessellation-domain-quads`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust constructs: #[spirv(tessellation_evaluation(triangles))] on '<probe>': the execution mode has no CrossGL spelling in the Rust importer; #[spirv(tessellation_evaluation(spacing_equal))] on '<probe>': the execution mode has no CrossGL spelling in the Rust importer; #[spirv(te`: `tessellation-evaluation`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier '<probe>' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target metal) [project.translate.undeclared-identifier]`: `unsigned-switch`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier 'output' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target metal) [project.translate.undeclared-identifier]`: `reserved-global-name`
- `project.translate.undeclared-identifier: UndeclaredIdentifierError: identifier 'x' in function '<probe>' is not declared: it is neither a local, parameter, stage or module variable, constant, constant-buffer member, enumerator, function or generic parameter of the program nor a CrossGL built-in value (target metal) [project.translate.undeclared-identifier]`: `deferred-initialization`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'Bits' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target metal) [project.translate.undeclared-type]`: `union`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'T' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target metal) [project.translate.undeclared-type]`: `generic-function`

</details>

<details>
<summary>2 untested: function 2</summary>

- `untested in the rust input row: the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `untested in the rust input row: the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`

</details>

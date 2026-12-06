# CrossTL translation matrix: SPIR-V to Rust

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native SPIR-V probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. Its compute probes also ran on a runtime. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 68.8 %: 307 supported, 132 refused, 7 wrong, 10 untested.

## Gaps

<details>
<summary>139 gaps: 132 refused, 7 wrong</summary>

Wrong, by cause:

- `on vulkan-lavapipe as SPIR-V from rust-gpu, the translation computes different results from the native probe` (4): `Distance`, `Length`, `OpDot`, `array`
- `[VUID-StandaloneSpirv-OpEntryPoint-N] Entry-point has conflicting output location assignment at location N, component N`: `multiple-render-targets`
- `error[E0282]: type annotations needed`: `integer-vector-arithmetic`
- `error[E0308]: mismatched types`: `unsigned-switch`

Refused, by diagnostic:

- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: resource: '__0' (B1) is not lowered to a rust-gpu resource binding; GLSL buffer block store: the block is passed by value, so a store would not reach the buffer; type: a dynamic array (Vec) needs an allocator, which rust-gpu shaders do not have (target rust) [project.` (66): `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atan2`, `Atanh`, `Ceil`, `Cos`, `Cosh`, `Cross`, `Exp`, `Exp2`, `FAbs`, `FClamp`, `FMax`, `FMin`, `FMix`, `Floor`, `Fma`, `Fract`, `Log`, `Log2`, `Normalize`, `OpDPdx`, `OpDPdxCoarse`, `OpDPdxFine`, `OpDPdy`, `OpDPdyCoarse`, `OpDPdyFine`, `OpFwidth`, `OpFwidthCoarse`, `OpFwidthFine`, `OpGroupNonUniformBitwiseAnd`, `OpGroupNonUniformBitwiseOr`, `OpGroupNonUniformBitwiseXor`, `OpGroupNonUniformBroadcast`, `OpGroupNonUniformBroadcastFirst`, `OpGroupNonUniformFAdd`, `OpGroupNonUniformFMax`, `OpGroupNonUniformFMin`, `OpGroupNonUniformFMul`, `OpGroupNonUniformIAdd`, `OpGroupNonUniformIMul`, `OpGroupNonUniformQuadBroadcast`, `OpGroupNonUniformQuadSwap`, `OpGroupNonUniformSMax`, `OpGroupNonUniformSMin`, `OpGroupNonUniformUMax`, `OpGroupNonUniformUMin`, `Pow`, `Reflect`, `Refract`, `Round`, `SMax`, `SMin`, `Sin`, `Sinh`, `Sqrt`, `Step`, `Tan`, `Tanh`, `Trunc`, `UMax`, `UMin`, `struct-buffer-copy`
- `project.translate.rust-refused: RustRefusal: Rust mesh stage requires outputtopology attribute` (10): `mesh-cull-primitive`, `mesh-layer`, `mesh-local-invocation-index`, `mesh-output-lines`, `mesh-output-points`, `mesh-per-primitive-output`, `mesh-primitive-id`, `mesh-task-payload`, `mesh-viewport-index`, `mesh-workgroup-id`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in <feature> is declared float4; rust-gpu delivers it as vec4 (target rust) [project.translate.rust-lowering-unsupported]` (9): `base-vertex`, `clip-distance`, `cull-distance`, `fragment-coordinate`, `instance-index`, `invariant-position`, `point-size`, `vertex`, `vertex-index`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: stage: tessellation evaluation value '<feature>' is not an array of one value per control point; built-in: '<feature>' is used by name, and the rust-gpu output binds no entry-point parameter for it; stage interface: module-scope input '<feature>' is not passe` (8): `tessellation-domain-isolines`, `tessellation-domain-quads`, `tessellation-evaluation`, `tessellation-level-input`, `tessellation-point-mode`, `tessellation-spacing-fractional-even`, `tessellation-spacing-fractional-odd`, `tessellation-winding-cw`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: built-in: '<feature>' is used by name, and the rust-gpu output binds no entry-point parameter for it (target rust) [project.translate.rust-lowering-unsupported]` (7): `geometry`, `geometry-input-lines`, `geometry-input-lines-adjacency`, `geometry-input-triangles`, `geometry-input-triangles-adjacency`, `geometry-output-line-strip`, `geometry-output-triangle-strip`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: global: 'payload' is written, and rust-gpu has no mutable statics (target rust) [project.translate.rust-lowering-unsupported]` (5): `any-hit`, `closest-hit`, `miss`, `ray-custom-attributes`, `ray-shader-record`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: resource: '_' (B1) is not lowered to a rust-gpu resource binding; GLSL buffer block store: the block is passed by value, so a store would not reach the buffer; type: a dynamic array (Vec) needs an allocator, which rust-gpu shaders do not have (target rust) [project.tr` (5): `buffer-row-major-matrix`, `matrix-buffer`, `nested-struct-buffer`, `struct-buffer`, `struct-buffer-packing`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: resource: '__1' (B2) is not lowered to a rust-gpu resource binding; GLSL buffer block store: the block is passed by value, so a store would not reach the buffer; type: a dynamic array (Vec) needs an allocator, which rust-gpu shaders do not have (target rust) [project.` (4): `OpGroupNonUniformShuffle`, `OpGroupNonUniformShuffleDown`, `OpGroupNonUniformShuffleUp`, `OpGroupNonUniformShuffleXor`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: resource: '__0' (B2) is not lowered to a rust-gpu resource binding; GLSL buffer block store: the block is passed by value, so a store would not reach the buffer; type: a dynamic array (Vec) needs an allocator, which rust-gpu shaders do not have (target rust) [project.` (2): `buffer-row-major-array`, `struct-array-buffer`
- `project.translate.rust-refused: RustRefusal: Unsupported <feature> stage parameter semantic for Rust codegen; expected u32 type` (2): `base-instance`, `draw-index`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: global: 'attributes' is written, and rust-gpu has no mutable statics (target rust) [project.translate.rust-lowering-unsupported]`: `ray-reported-attributes`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: global: 'data' is written, and rust-gpu has no mutable statics (target rust) [project.translate.rust-lowering-unsupported]`: `callable`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (imageBuffer) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]`: `storage-texel-buffer`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in gl_PointCoord is declared float2; rust-gpu delivers it as vec2 (target rust) [project.translate.rust-lowering-unsupported]`: `point-coordinate`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in gl_BaryCoordEXT is declared float3; rust-gpu delivers it as vec3 (target rust) [project.translate.rust-lowering-unsupported]`: `barycentric-coordinate`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in gl_SampleMaskIn is not a rust-gpu fragment input (target rust) [project.translate.rust-lowering-unsupported]`: `sample-mask-input`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: stage: built-in gl_SampleMask is not a rust-gpu fragment output (target rust) [project.translate.rust-lowering-unsupported]`: `sample-mask`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: ray tracing: ray_generation entry point '<probe>': 'CallShader' hands on a value that is not a variable; global: 'data' is written, and rust-gpu has no mutable statics; ray tracing: 'CallShader' hands on '?', which is not a ray tracing entry parameter of the function (ta`: `ray-callable-data`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: ray tracing: ray_generation entry point '<probe>': 'TraceRay' hands on a value that is not a variable; global: 'payload' is written, and rust-gpu has no mutable statics; ray tracing: 'TraceRay' with N arguments has no rust-gpu lowering (target rust) [project.translate.r`: `ray-payload`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: stage: geometry input 'gl_InvocationID' is not an array of one value per input vertex; built-in: 'gl_PerVertex' is used by name, and the rust-gpu output binds no entry-point parameter for it; stage interface: module-scope input 'gl_InvocationID' is not passed to an en`: `geometry-invocations`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: stage: tessellation control value 'gl_InvocationID' is not an array of one value per control point; stage interface: module-scope input 'gl_InvocationID' is not passed to an entry point; the rust-gpu output takes stage inputs and outputs as entry-point parameters only`: `tessellation-control`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: stage: tessellation control value 'gl_InvocationID' is not an array of one value per control point; stage: tessellation control value 'gl_PatchVerticesIn' is not an array of one value per control point; stage interface: module-scope input 'gl_InvocationID' is not pass`: `tessellation-patch-vertices`
- `project.translate.rust-refused: RustRefusal: Rust mesh stage requires outputtopology attribute`: `mesh`
- `project.translate.rust-refused: RustRefusal: type: glam has no 2x3 matrix of f32 (Mat2x3<f32>); rust-gpu shaders have square f32 and f64 matrices`: `matrix-resize`

</details>

<details>
<summary>10 untested: control-flow 1, graphics 4, operator 1, type 4</summary>

- `dxc or spirv-dis is not installed` (9): `bool-bitwise`, `enum-constant`, `generic-function`, `struct-method`, `tessellation-control-point-mode`, `tessellation-control-spacing-fractional-even`, `tessellation-control-spacing-fractional-odd`, `tessellation-control-winding-ccw`, `type-alias`
- `slangc or spirv-dis is not installed`: `pointer-local`

</details>

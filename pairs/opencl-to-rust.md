# CrossTL translation matrix: OpenCL C to Rust

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature Rust has too straight to Rust, and rust-gpu checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 78.7 %: 196 supported, 37 refused, 16 wrong, 1 untested.

## Gaps

<details>
<summary>53 gaps: 37 refused, 16 wrong</summary>

Wrong, by cause:

- `error[E0425]: cannot find type 'ptr' in this scope` (12): `buffer-element-argument`, `buffer-in-helper`, `conditional-side-effect`, `indexed-compound-assignment`, `inout-argument-lvalues`, `inout-parameter`, `loop-condition-call`, `out-parameter`, `out-parameter-forwarding`, `pointer-local`, `shared-memory-in-helper`, `void-return`
- `error[E0308]: mismatched types` (3): `constant-struct`, `struct-constructor`, `zero-initializer`
- `error[E0600]: cannot apply unary operator '-' to type 'spirv_std::glam::BVec2'`: `vector-conversion`

Refused, by diagnostic:

- `project.translate.rust-fixed-sampler-state-unsupported: FixedSamplerStateUnsupportedError: fixed sampler state sampler(...) cannot be expressed for rust: rust has no shader-declared sampler state (target rust) [project.translate.rust-fixed-sampler-state-unsupported]` (8): `sampled-texture`, `shared-sampler`, `texture-1d`, `texture-1d-array`, `texture-2d-array`, `texture-3d`, `texture-argument`, `texture-in-helper`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: constant block 'probe_Args': type 'f32' has no uniform-block layout (target rust) [project.translate.rust-lowering-unsupported]` (5): `uniform-cbuffer-vector`, `uniform-members`, `uniform-std140-array`, `uniform-std140-vector`, `uniform-vector-packing`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: '<feature>' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]` (3): `distance`, `nan`, `select`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (image2D) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]` (3): `read-write-image`, `storage-image`, `unorm-storage-image`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: atomic: <feature>'s location is not in a storage buffer or workgroup memory, so no other invocation shares it (target rust) [project.translate.rust-lowering-unsupported]` (2): `atomic_load`, `atomic_store`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: built-in: '<feature>' is used by name, and the rust-gpu output binds no entry-point parameter for it (target rust) [project.translate.rust-lowering-unsupported]` (2): `subgroup-size`, `subgroup-size-in-helper`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: constant block 'probe_Args': type 'u32' has no uniform-block layout (target rust) [project.translate.rust-lowering-unsupported]` (2): `uniform-bool`, `uniform-unsigned`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N constructs: function: 'any' has no rust-gpu lowering for these operands; function: 'all' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]` (2): `integer-vector-comparison`, `vector-comparison`
- `project.translate.opencl-printf-value-unsupported: OpenCLPrintfValueUnsupportedError: OpenCL C printf returns an int (N, or -N on failure), and CrossGL printf, the Vulkan debug print, returns nothing, so its result cannot be read [project.translate.opencl-printf-value-unsupported]`: `printf`
- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: read_imagef on tex: image1d_buffer_t has no CrossGL read (a depth image read returns one float, and a buffer image is not a texture) [project.translate.opencl-image-read-unsupported]`: `texel-buffer`
- `project.translate.opencl-record-semantics-unsupported: OpenCLRecordSemanticError: OpenCL union overlapping storage access from 'f' to 'u' is unsupported for record 'Bits' in object 'b'`: `union`
- `project.translate.rust-ast-node-unlowered: GeneratedAstTextError: the rust emitter has no lowering for an AST node and printed it instead of rust code: PointerAccessNode(pointer=IdentifierNode(name=q), member=a) = (PointerAccessNode(pointer=IdentifierNode(name=q), member=a) + v[N]); (target rust) [project.translate.rust-ast-node-unlowered]`: `aggregate-inout-parameter`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: constant block 'probe_Args': type 'i32' has no uniform-block layout (target rust) [project.translate.rust-lowering-unsupported]`: `uniform-integer`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (image1D) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]`: `storage-image-1d`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (image2DArray) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]`: `storage-image-array`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (image3D) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]`: `storage-image-3d`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (imageBuffer) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]`: `storage-texel-buffer`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: resource: storage image 'img' (uimage2D) has no format layout qualifier, and rust-gpu storage images without a format need the StorageImage*WithoutFormat capabilities (target rust) [project.translate.rust-lowering-unsupported]`: `integer-storage-image`

</details>

<details>
<summary>1 untested: function 1</summary>

- `the target's own probe is rejected: error: Hypot not supported yet`: `hypot`

</details>

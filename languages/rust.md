<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# Rust

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/rust.rst) describes how CrossTL translates Rust.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 96.0 % | 884 | 37 | 0 | 11 | 677 on vulkan-lavapipe | rust-gpu 0.11.0 (rustc 1.99.0-nightly (d453bdd8f 2026-08-14)) |
| input | 98.5 % | 907 | 13 | 1 | 11 | 704 on vulkan-lavapipe | rust-gpu 0.11.0 (rustc 1.99.0-nightly (d453bdd8f 2026-08-14)) |

## Feature lists

- [rust-gpu 0.11.0 spirv_std::arch](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module atomics](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/atomics.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module barrier](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/barrier.rs), pinned at `62401280ab4b`
- [glam 0.34.1 BVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/bool/bvec2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 BVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/bool/bvec3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 BVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/bool/bvec4.rs), pinned at `f5c5a6b635c5`
- [rust-gpu 0.11.0 spirv_std::ByteAddressableBuffer methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/byte_addressable_buffer.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module demote_to_helper_invocation_ext](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/demote_to_helper_invocation_ext.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module derivative](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/derivative.rs), pinned at `62401280ab4b`
- [glam 0.34.1 DMat2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dmat2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 DMat3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dmat3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 DMat4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dmat4.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 DQuat](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dquat.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 DVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dvec2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 DVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dvec3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 DVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f64/dvec4.rs), pinned at `f5c5a6b635c5`
- [num-traits 0.2.19 Float trait](https://github.com/rust-num/num-traits/blob/7ec3d41d39b28190ec1d42db38021107b3951f3a/src/float.rs), pinned at `7ec3d41d39b2`
- [rust-gpu 0.11.0 spirv_std::image Image and SampledImage methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/image.rs), pinned at `62401280ab4b`
- [glam 0.34.1 IVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/i32/ivec2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 IVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/i32/ivec3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 IVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/i32/ivec4.rs), pinned at `f5c5a6b635c5`
- [rust-gpu 0.11.0 spirv_std debug_printf macros](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/macros/src/lib.rs), pinned at `62401280ab4b`
- [glam 0.34.1 Mat2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/mat2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Mat3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/mat3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Mat3A](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/mat3a.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Mat4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/mat4.rs), pinned at `f5c5a6b635c5`
- [rust-gpu 0.11.0 spirv_std::arch, module mesh_shading](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/mesh_shading.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::float packing functions](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/float.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module primitive](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/primitive.rs), pinned at `62401280ab4b`
- [glam 0.34.1 Quat](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/quat.rs), pinned at `f5c5a6b635c5`
- [rust-gpu 0.11.0 spirv_std::ray_tracing RayQuery and AccelerationStructure methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/ray_tracing.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module ray_tracing](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/ray_tracing.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::RuntimeArray methods](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/runtime_array.rs), pinned at `62401280ab4b`
- [rust-gpu 0.11.0 spirv_std::arch, module subgroup](https://github.com/Rust-GPU/rust-gpu/blob/62401280ab4b512c734ad1aceee7553385e17418/crates/spirv-std/src/arch/subgroup.rs), pinned at `62401280ab4b`
- [glam 0.34.1 UVec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/u32/uvec2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 UVec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/u32/uvec3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 UVec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/u32/uvec4.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Vec2](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/vec2.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Vec3](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/vec3.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Vec3A](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/vec3a.rs), pinned at `f5c5a6b635c5`
- [glam 0.34.1 Vec4](https://github.com/bitshifter/glam-rs/blob/f5c5a6b635c5be1b7e904808175470ed0f29f4ff/src/f32/scalar/vec4.rs), pinned at `f5c5a6b635c5`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | output | input |
|---|---:|---:|
| compute | 29/29 | 29/29 |
| control-flow | 54/54 | 54/54 |
| function | 547/584 | 572/584 |
| graphics | 64/64 | 64/64 |
| operator | 47/47 | 47/47 |
| resource | 64/64 | 62/64 |
| stage | 14/14 | 14/14 |
| type | 65/65 | 65/65 |

## Translation pairs

The cells of the translation matrix that translate Rust straight to another language or another language straight to it, measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| Rust | CUDA | [99.2 %](../pairs/rust-to-cuda.md) | 264 | 2 | 0 | 1 | compile-only |
| Rust | GLSL ES | [98.9 %](../pairs/rust-to-gles.md) | 440 | 3 | 2 | 5 | compile-only |
| Rust | GLSL | [98.2 %](../pairs/rust-to-glsl.md) | 485 | 6 | 3 | 0 | yes |
| Rust | HIP | [99.3 %](../pairs/rust-to-hip.md) | 267 | 2 | 0 | 1 | compile-only |
| Rust | HLSL | [98.2 %](../pairs/rust-to-hlsl.md) | 499 | 7 | 2 | 0 | yes |
| Rust | Metal | [98.3 %](../pairs/rust-to-metal.md) | 416 | 4 | 3 | 2 | compile-only |
| Rust | Mojo | [100.0 %](../pairs/rust-to-mojo.md) | 264 | 0 | 0 | 1 | compile-only |
| Rust | Slang | [99.0 %](../pairs/rust-to-slang.md) | 481 | 4 | 1 | 0 | yes |
| Rust | SPIR-V | [98.6 %](../pairs/rust-to-spirv.md) | 481 | 6 | 1 | 0 | yes |
| Rust | WebGL | [100.0 %](../pairs/rust-to-webgl.md) | 14 | 0 | 0 | 4 | compile-only |
| Rust | WGSL | [98.4 %](../pairs/rust-to-wgsl.md) | 380 | 4 | 2 | 1 | yes |
| CUDA | Rust | [100.0 %](../pairs/cuda-to-rust.md) | 273 | 0 | 0 | 2 | yes |
| GLSL ES | Rust | [99.3 %](../pairs/gles-to-rust.md) | 415 | 3 | 0 | 5 | compile-only |
| GLSL | Rust | [99.1 %](../pairs/glsl-to-rust.md) | 465 | 3 | 1 | 0 | yes |
| HIP | Rust | [100.0 %](../pairs/hip-to-rust.md) | 277 | 0 | 0 | 2 | yes |
| HLSL | Rust | [85.9 %](../pairs/hlsl-to-rust.md) | 483 | 18 | 61 | 0 | yes |
| Metal | Rust | [99.3 %](../pairs/metal-to-rust.md) | 408 | 3 | 0 | 2 | yes |
| Mojo | Rust | [93.5 %](../pairs/mojo-to-rust.md) | 229 | 4 | 12 | 1 | yes |
| OpenCL C | Rust | [96.5 %](../pairs/opencl-to-rust.md) | 245 | 1 | 8 | 1 | yes |
| Slang | Rust | [97.7 %](../pairs/slang-to-rust.md) | 458 | 9 | 2 | 0 | yes |
| SPIR-V | Rust | [100.0 %](../pairs/spirv-to-rust.md) | 462 | 0 | 0 | 0 | yes |
| WebGL | Rust | [98.8 %](../pairs/webgl-to-rust.md) | 251 | 3 | 0 | 0 | compile-only |
| WGSL | Rust | [100.0 %](../pairs/wgsl-to-rust.md) | 358 | 0 | 0 | 1 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Refused, by diagnostic:

- `CrossGL has no spelling for this operation: no CrossGL function returns an optional value` (8): `IVec3::checked_add`, `IVec3::checked_add_unsigned`, `IVec3::checked_div`, `IVec3::checked_manhattan_distance`, `IVec3::checked_sub`, `IVec3::checked_sub_unsigned`, `UVec3::checked_add_signed`, `Vec3::try_normalize`
- `CrossGL has no spelling for this operation: no CrossGL built-in computes it` (6): `Mat4::from_euler`, `Mat4::to_euler`, `Mat4::to_scale_rotation_translation`, `Quat::from_euler`, `Quat::to_axis_angle`, `Quat::to_euler`
- `CrossGL has no spelling for this operation: CrossGL declares a byte-address buffer as a resource, and makes none from a storage buffer or from another` (3): `ByteAddressableBuffer::as_ref`, `ByteAddressableBuffer::from_mut_slice`, `ByteAddressableBuffer::from_slice`
- `CrossGL has no spelling for this operation: no CrossGL function converts a matrix to an array` (3): `Mat4::to_cols_array`, `Mat4::to_cols_array_2d`, `Mat4::to_rows_array`
- `CrossGL has no spelling for this operation: CrossGL declares an acceleration structure as a resource, and makes none from an address` (2): `AccelerationStructure::from_u64`, `AccelerationStructure::from_vec`
- `CrossGL has no spelling for this operation: no CrossGL function converts a vector to an array` (2): `Quat::to_array`, `Vec3::to_array`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: ray query: '<feature>' returns a 4x3 or 3x4 matrix, and glam has no non-square matrix type; only a column of an object-to-world matrix at a literal index is a value (target rust) [project.translate.rust-lowering-unsupported]` (2): `RayQuery::get_candidate_intersection_object_to_world`, `RayQuery::get_committed_intersection_object_to_world`
- `CrossGL has no spelling for this operation: CrossGL has no closures or function values`: `Vec3::map`
- `CrossGL has no spelling for this operation: CrossGL has no references to a matrix's columns`: `Mat4::col_mut`
- `CrossGL has no spelling for this operation: no CrossGL function changes a row of a matrix in place`: `Mat4::set_row`
- `CrossGL has no spelling for this operation: no CrossGL function changes an element of a vector in place`: `BVec3::set`
- `CrossGL has no spelling for this operation: no CrossGL function returns a float's category`: `Float::classify`
- `CrossGL has no spelling for this operation: no CrossGL function returns a float's mantissa, exponent and sign as integers`: `Float::integer_decode`
- `CrossGL has no spelling for this operation: no CrossGL function returns a vector's direction and length together`: `Vec3::normalize_and_length`
- `CrossGL has no spelling for this operation: no CrossGL function returns two vectors orthonormal to a vector`: `Vec3::any_orthonormal_pair`
- `project.translate.rust-shadow-sample-unsupported: ShadowSampleUnsupportedError: operation 'textureProj' on sampler2DShadow cannot be lowered to a depth comparison: CrossGL has no compare form with a level-of-detail bias for this target (HLSL SampleCmpBias needs Shader Model N.N, and WGSL has no biased comparison); sample with textureCompare, or with textureCompareLod at an expl`: `Image::sample_depth_reference_with_project_coordinate_with(bias)`
- `project.translate.rust-shadow-sample-unsupported: ShadowSampleUnsupportedError: operation 'texture' on sampler2DShadow cannot be lowered to a depth comparison: CrossGL has no compare form with a level-of-detail bias for this target (HLSL SampleCmpBias needs Shader Model N.N, and WGSL has no biased comparison); sample with textureCompare, or with textureCompareLod at an explicit`: `Image::sample_depth_reference_with(bias)`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'demote_to_helper_invocation' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target rust) [project.translate.undeclared-function]`: `demote_to_helper_invocation`

Untested, by reason:

- `the probe itself is rejected: error: cannot cast between pointer types` (4): `IVec3::chebyshev_distance`, `Mat4::write_cols_to_slice`, `Quat::write_to_slice`, `Vec3::write_to_slice`
- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

### Input

Wrong, by cause ([open bug issues](https://github.com/CrossGL/crosstl/issues?q=is:issue%20is:open%20label:coverage%20label:bug%20label:backend:rust%20label:direction:input)):

- `on vulkan-lavapipe as SPIR-V from rust-gpu, the translation computes different results from the native probe`: `IVec3::saturating_div`

Refused, by diagnostic:

- `project.translate.rust-geometry-stream-unsupported: GeometryStreamUnsupportedError: geometry entry point parameter '<probe>' (no system value) is neither the input primitive, the output stream, SV_GSInstanceID nor SV_PrimitiveID; rust geometry shaders write vertices through stage outputs and EmitVertex() (target rust) [project.translate.rust-geometry-stream-unsupported]` (3): `emit_stream_vertex`, `end_primitive`, `end_stream_primitive`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: inline assembly 'asm!' is written for one instruction set, and CrossGL has no inline assembly (target cgl) [project.translate.rust-import-unsupported]` (2): `texel-buffer`, `texture-1d-array`
- `project.translate.rust-geometry-stream-unsupported: GeometryStreamUnsupportedError: geometry entry point parameter '<probe>' (no system value) is neither the input primitive, the output stream, SV_GSInstanceID nor SV_PrimitiveID; rust geometry shaders write vertices through stage outputs and EmitVertex() (target rust) [project.translate.rust-geometry-stream-unsupported]`: `emit_vertex`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: the macro 'spirv_std::debug_printf!' has no CrossGL translation: its expansion is not known to the importer (target cgl) [project.translate.rust-import-unsupported]`: `debug_printf!`
- `project.translate.rust-import-unsupported: RustImportRefused: CrossGL cannot represent N Rust construct: the macro 'spirv_std::debug_printfln!' has no CrossGL translation: its expansion is not known to the importer (target cgl) [project.translate.rust-import-unsupported]`: `debug_printfln!`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'spirv_std::ray_tracing::AccelerationStructure::from_u64' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]`: `AccelerationStructure::from_u64`
- `project.translate.rust-lowering-unsupported: RustLoweringRefused: Rust cannot lower N construct: function: 'spirv_std::ray_tracing::AccelerationStructure::from_vec' has no rust-gpu lowering for these operands (target rust) [project.translate.rust-lowering-unsupported]`: `AccelerationStructure::from_vec`
- `project.translate.rust-refused: RustRefusal: Unsupported Rust texture member operation sample_depth_reference_with`: `Image::sample_depth_reference_with(bias)`
- `project.translate.rust-refused: RustRefusal: Unsupported Rust texture member operation sample_depth_reference_with_project_coordinate_with`: `Image::sample_depth_reference_with_project_coordinate_with(bias)`
- `project.translate.rust-tuple-field: TupleFieldUnsupportedError: tuple field access '.N' is not supported: no rust lowering exists for tuple values (target rust) [project.translate.rust-tuple-field]`: `Float::integer_decode`

Untested, by reason:

- `the probe itself is rejected: error: cannot cast between pointer types` (4): `IVec3::chebyshev_distance`, `Mat4::write_cols_to_slice`, `Quat::write_to_slice`, `Vec3::write_to_slice`
- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

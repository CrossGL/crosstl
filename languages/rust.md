<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# Rust

Measured on commit [`54b4178`](https://github.com/CrossGL/crosstl/commit/54b417857cc0770748c41f14ab397bc3fff26223) at 2027-01-02T13:30:13Z (CrossTL 4.0.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

The [backend guide](https://github.com/CrossGL/crosstl/blob/main/docs/source/backends/rust.rst) describes how CrossTL translates Rust.

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | 100.0 % | 925 | 0 | 0 | 8 | 864 on vulkan-lavapipe | rust-gpu 0.11.0 (rustc 1.99.0-nightly (d453bdd8f 2026-08-14)) |
| input | 100.0 % | 925 | 0 | 0 | 8 | 864 on vulkan-lavapipe | rust-gpu 0.11.0 (rustc 1.99.0-nightly (d453bdd8f 2026-08-14)) |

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
| function | 587/587 | 587/587 |
| graphics | 64/64 | 64/64 |
| operator | 47/47 | 47/47 |
| resource | 65/65 | 65/65 |
| stage | 14/14 | 14/14 |
| type | 65/65 | 65/65 |

## Translation pairs

The cells of the translation matrix that translate Rust straight to another language or another language straight to it, measured on commit [`af772e3`](https://github.com/CrossGL/crosstl/commit/af772e376fc12bb671b59b52ac74889136654e69) at 2027-01-02T10:40:31Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| Rust | CUDA | [100.0 %](../pairs/rust-to-cuda.md) | 263 | 0 | 0 | 2 | compile-only |
| Rust | GLSL ES | [100.0 %](../pairs/rust-to-gles.md) | 448 | 0 | 0 | 2 | yes |
| Rust | GLSL | [100.0 %](../pairs/rust-to-glsl.md) | 494 | 0 | 0 | 0 | yes |
| Rust | HIP | [100.0 %](../pairs/rust-to-hip.md) | 266 | 0 | 0 | 2 | compile-only |
| Rust | HLSL | [100.0 %](../pairs/rust-to-hlsl.md) | 506 | 0 | 0 | 0 | yes |
| Rust | Metal | [100.0 %](../pairs/rust-to-metal.md) | 421 | 0 | 0 | 3 | compile-only |
| Rust | Mojo | [100.0 %](../pairs/rust-to-mojo.md) | 265 | 0 | 0 | 1 | compile-only |
| Rust | OpenCL C | [100.0 %](../pairs/rust-to-opencl.md) | 306 | 0 | 0 | 4 | yes |
| Rust | Slang | [100.0 %](../pairs/rust-to-slang.md) | 481 | 0 | 0 | 1 | yes |
| Rust | SPIR-V | [100.0 %](../pairs/rust-to-spirv.md) | 490 | 0 | 0 | 0 | yes |
| Rust | WebGL | [100.0 %](../pairs/rust-to-webgl.md) | 18 | 0 | 0 | 0 | compile-only |
| Rust | WGSL | [99.0 %](../pairs/rust-to-wgsl.md) | 382 | 4 | 0 | 0 | yes |
| CUDA | Rust | [100.0 %](../pairs/cuda-to-rust.md) | 273 | 0 | 0 | 4 | yes |
| GLSL ES | Rust | [100.0 %](../pairs/gles-to-rust.md) | 421 | 0 | 0 | 2 | yes |
| GLSL | Rust | [100.0 %](../pairs/glsl-to-rust.md) | 469 | 0 | 0 | 0 | yes |
| HIP | Rust | [100.0 %](../pairs/hip-to-rust.md) | 277 | 0 | 0 | 4 | yes |
| HLSL | Rust | [100.0 %](../pairs/hlsl-to-rust.md) | 563 | 0 | 0 | 0 | yes |
| Metal | Rust | [100.0 %](../pairs/metal-to-rust.md) | 412 | 0 | 0 | 3 | yes |
| Mojo | Rust | [100.0 %](../pairs/mojo-to-rust.md) | 248 | 0 | 0 | 1 | yes |
| OpenCL C | Rust | [99.7 %](../pairs/opencl-to-rust.md) | 309 | 0 | 1 | 4 | yes |
| Slang | Rust | [99.8 %](../pairs/slang-to-rust.md) | 468 | 1 | 0 | 1 | yes |
| SPIR-V | Rust | [100.0 %](../pairs/spirv-to-rust.md) | 463 | 0 | 0 | 0 | yes |
| WebGL | Rust | [100.0 %](../pairs/webgl-to-rust.md) | 254 | 0 | 0 | 0 | compile-only |
| WGSL | Rust | [100.0 %](../pairs/wgsl-to-rust.md) | 358 | 0 | 0 | 0 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Output

Untested, by reason:

- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: cannot cast between pointer types`: `IVec3::chebyshev_distance`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

### Input

Untested, by reason:

- `the probe itself is rejected: error: checked mul is not supported yet` (2): `IVec3::checked_mul`, `IVec3::saturating_mul`
- `the probe itself is rejected: error: Fdim not supported yet`: `Float::abs_sub`
- `the probe itself is rejected: error: Hypot not supported yet`: `Float::hypot`
- `the probe itself is rejected: error: cannot cast between pointer types`: `IVec3::chebyshev_distance`
- `the probe itself is rejected: error: saturating_add is not implemented yet`: `IVec3::saturating_add`
- `the probe itself is rejected: error: saturating_sub is not implemented yet`: `IVec3::saturating_sub`
- `the probe itself is rejected: error: unsupported constant of type 'u128'`: `Mat4::try_inverse`

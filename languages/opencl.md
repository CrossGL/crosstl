<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# OpenCL C

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z (CrossTL 3.9.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | not offered | | | | | | |
| input | 76.0 % | 567 | 179 | 0 | 0 | compile-only | clang (Ubuntu clang version 18.1.3 (1ubuntu1)) |

OpenCL C output is not offered: CrossTL has no OpenCL C generator.

## Feature lists

- [LLVM 18.1.3 OpenCL C built-in function declarations](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c.h), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C as_type operators and printf](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c-base.h), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C pipe, enqueue and address-space built-ins](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/Builtins.def), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C keyword operators](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/TokenKinds.def), pinned at `c13b7485b879`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | input |
|---|---:|
| compute | 23/27 |
| control-flow | 55/57 |
| function | 345/515 |
| operator | 44/44 |
| resource | 44/45 |
| stage | 1/1 |
| type | 55/57 |

## Translation pairs

The cells of the translation matrix that translate OpenCL C straight to another language or another language straight to it, measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-11T17:37:47Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| OpenCL C | CUDA | [95.6 %](../pairs/opencl-to-cuda.md) | 239 | 9 | 2 | 0 | compile-only |
| OpenCL C | GLSL ES | [98.4 %](../pairs/opencl-to-gles.md) | 241 | 4 | 0 | 2 | compile-only |
| OpenCL C | GLSL | [99.2 %](../pairs/opencl-to-glsl.md) | 249 | 2 | 0 | 0 | compile-only |
| OpenCL C | HIP | [95.2 %](../pairs/opencl-to-hip.md) | 240 | 9 | 3 | 0 | compile-only |
| OpenCL C | Metal | [98.6 %](../pairs/opencl-to-metal.md) | 273 | 2 | 2 | 0 | compile-only |
| OpenCL C | Mojo | [90.3 %](../pairs/opencl-to-mojo.md) | 204 | 17 | 5 | 0 | compile-only |
| OpenCL C | Rust | [78.7 %](../pairs/opencl-to-rust.md) | 196 | 37 | 16 | 1 | compile-only |
| OpenCL C | Slang | [90.1 %](../pairs/opencl-to-slang.md) | 236 | 26 | 0 | 0 | compile-only |
| OpenCL C | SPIR-V | [96.1 %](../pairs/opencl-to-spirv.md) | 247 | 10 | 0 | 0 | compile-only |
| OpenCL C | WGSL | [84.7 %](../pairs/opencl-to-wgsl.md) | 199 | 33 | 3 | 0 | compile-only |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Input

Refused, by diagnostic:

- `project.translate.undeclared-function: UndeclaredFunctionError: function '<feature>' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]` (46): `as_size_t`, `async_work_group_strided_copy`, `atomic_init`, `dot_4x8packed_ss_int`, `dot_4x8packed_su_int`, `dot_4x8packed_us_int`, `dot_4x8packed_uu_uint`, `dot_acc_sat`, `dot_acc_sat_4x8packed_ss_int`, `dot_acc_sat_4x8packed_su_int`, `dot_acc_sat_4x8packed_us_int`, `dot_acc_sat_4x8packed_uu_uint`, `get_fence`, `get_image_array_size`, `get_image_channel_data_type`, `get_image_channel_order`, `get_image_depth`, `get_image_dim`, `get_image_height`, `get_image_num_mip_levels`, `get_image_width`, `lgamma_r`, `maxmag`, `minmag`, `pown`, `read_imageh`, `read_imagei`, `read_imageui`, `rootn`, `shuffle`, `shuffle2`, `sub_group_non_uniform_reduce_and`, `sub_group_non_uniform_reduce_or`, `sub_group_non_uniform_reduce_xor`, `to_global`, `to_local`, `to_private`, `upsample`, `vec_step`, `vload_half`, `vstore_half`, `vstore_half_rte`, `vstore_half_rtn`, `vstore_half_rtp`, `vstore_half_rtz`, `write_imageh`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to '<feature>', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]` (24): `atomic_load`, `atomic_load_explicit`, `atomic_store`, `atomic_store_explicit`, `cbrt`, `clz`, `ctz`, `erf`, `erfc`, `expm1`, `hadd`, `hypot`, `lgamma`, `log1p`, `logb`, `mad24`, `mul24`, `nan`, `popcount`, `remainder`, `remquo`, `rhadd`, `rotate`, `tgamma`
- `project.translate.opencl-conversion-unsupported: OpenCLConversionUnsupportedError: <feature> saturates or rounds to a N-bit integer, which the convert_sat rule family does not cover [project.translate.opencl-conversion-unsupported]` (16): `convert_long_rte`, `convert_long_rtn`, `convert_long_rtp`, `convert_long_sat`, `convert_long_sat_rte`, `convert_long_sat_rtn`, `convert_long_sat_rtp`, `convert_long_sat_rtz`, `convert_ulong_rte`, `convert_ulong_rtn`, `convert_ulong_rtp`, `convert_ulong_sat`, `convert_ulong_sat_rte`, `convert_ulong_sat_rtn`, `convert_ulong_sat_rtp`, `convert_ulong_sat_rtz`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'reserve_id_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (13): `commit_read_pipe`, `commit_write_pipe`, `is_valid_reserve_id`, `reserve_read_pipe`, `reserve_write_pipe`, `sub_group_commit_read_pipe`, `sub_group_commit_write_pipe`, `sub_group_reserve_read_pipe`, `sub_group_reserve_write_pipe`, `work_group_commit_read_pipe`, `work_group_commit_write_pipe`, `work_group_reserve_read_pipe`, `work_group_reserve_write_pipe`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'doubleBitsToLong', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]` (5): `as_intptr_t`, `as_long`, `as_ptrdiff_t`, `as_uintptr_t`, `as_ulong`
- `project.translate.directx-metal-math-function-unsupported: MetalMathFunctionUnsupportedError: <feature> is exact at integers and half-integers, which directx has no function for, and CrossTL does not lower it with an exact range reduction yet (target directx) [project.translate.directx-metal-math-function-unsupported]` (5): `acospi`, `asinpi`, `atan2pi`, `atanpi`, `tanpi`
- `project.translate.opencl-block-unsupported: OpenCLBlockUnsupportedError: OpenCL block literals have no CrossGL equivalent: CrossGL has no closures or function values [project.translate.opencl-block-unsupported]` (5): `enqueue_kernel`, `get_kernel_max_sub_group_size_for_ndrange`, `get_kernel_preferred_work_group_size_multiple`, `get_kernel_sub_group_count_for_ndrange`, `get_kernel_work_group_size`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event, <feature>` (4): `is_valid_event`, `release_event`, `retain_event`, `set_user_event_status`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'atomic_flag' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (4): `atomic_flag_clear`, `atomic_flag_clear_explicit`, `atomic_flag_test_and_set`, `atomic_flag_test_and_set_explicit`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'pipe_i32' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (4): `get_pipe_max_packets`, `get_pipe_num_packets`, `read_pipe`, `write_pipe`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: <feature>: HLSL output has no value for it in this function; its name would be an undeclared HLSL identifier (target directx) [project.translate.directx-lowering-unsupported]` (3): `num-subgroups-in-helper`, `subgroup-id-in-helper`, `subgroup-size-in-helper`
- `project.translate.opencl-conversion-unsupported: OpenCLConversionUnsupportedError: <feature> rounds to a floating-point type in mode _rtn; CrossGL conversions to floating-point types round to nearest even [project.translate.opencl-conversion-unsupported]` (3): `convert_double_rtn`, `convert_float_rtn`, `convert_half_rtn`
- `project.translate.opencl-conversion-unsupported: OpenCLConversionUnsupportedError: <feature> rounds to a floating-point type in mode _rtp; CrossGL conversions to floating-point types round to nearest even [project.translate.opencl-conversion-unsupported]` (3): `convert_double_rtp`, `convert_float_rtp`, `convert_half_rtp`
- `project.translate.opencl-conversion-unsupported: OpenCLConversionUnsupportedError: <feature> rounds to a floating-point type in mode _rtz; CrossGL conversions to floating-point types round to nearest even [project.translate.opencl-conversion-unsupported]` (3): `convert_double_rtz`, `convert_float_rtz`, `convert_half_rtz`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'ndrange_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (3): `ndrange_1D`, `ndrange_2D`, `ndrange_3D`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event`: `create_user_event`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: capture_event_profiling_info, create_user_event`: `capture_event_profiling_info`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event`: `enqueue_marker`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL event/local-memory builtins require semantics not preserved by target lowering: async_work_group_copy`: `async_work_group_copy`
- `project.translate.directx-contextual-conversion-unrepresentable: DirectXContextualConversionError: DirectX canonical select requires a resolved boolean scalar or vector condition`: `select`
- `project.translate.directx-device-variable-unsupported: DeviceVariableUnsupportedError: device variable 'acc' is one object shared by every invocation, and directx output has no program-scope device memory to hold it; bind it as a buffer instead (target directx) [project.translate.directx-device-variable-unsupported]`: `device-global`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'absdiff', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `abs_diff`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'addsat', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `add_sat`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'longBitsToDouble', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `as_double`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'madhi', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `mad_hi`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'madsat', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `mad_sat`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'mulhi', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `mul_hi`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: function: call to 'subsat', a built-in function of another shading language that DirectX does not define and the program does not declare (target directx) [project.translate.directx-lowering-unsupported]`: `sub_sat`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: resource '<probe>' is volatile: HLSL has no volatile resource qualifier (DXC rejects 'volatile' on a global), and globallycoherent does not keep the compiler from merging or removing repeated accesses (target directx) [project.translate.directx-lowering-unsupported]`: `volatile-buffer`
- `project.translate.directx-private-pointer-unsupported: DirectXPrivatePointerParameterError: DirectX private pointer parameter 'absorb.q' has no provable bounded span`: `aggregate-inout-parameter`
- `project.translate.directx-private-pointer-unsupported: DirectXPrivatePointerParameterError: DirectX private pointer parameter 'grow.a' is called with both scalar and array backing objects`: `inout-argument-lvalues`
- `project.translate.directx-software-subgroup-invalid: DirectXSoftwareSubgroupError: DirectX subgroup execution barriers require checked software subgroup lowering with uniform workgroup participation`: `sub_group_barrier`
- `project.translate.directx-unnormalized-sampler-coordinates-unsupported: FixedSamplerCoordinatesUnsupportedError: fixed sampler 'u1' uses pixel coordinates (coord::pixel), which directx cannot bind: Direct3D samplers have no unnormalized coordinates, and Vulkan allows them only for single-level images sampled without LOD, offsets or comparison (target directx) [project.translate.directx-unnormaliz…`: `read_imagef`
- `project.translate.opencl-printf-value-unsupported: OpenCLPrintfValueUnsupportedError: OpenCL C printf returns an int (N, or -N on failure), and CrossGL printf, the Vulkan debug print, returns nothing, so its result cannot be read [project.translate.opencl-printf-value-unsupported]`: `printf`
- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: read_imagef on tex: image1d_buffer_t has no CrossGL read (a depth image read returns one float, and a buffer image is not a texture) [project.translate.opencl-image-read-unsupported]`: `texel-buffer`
- `project.translate.opencl-record-semantics-unsupported: OpenCLRecordSemanticError: OpenCL union overlapping storage access from 'f' to 'u' is unsupported for record 'Bits' in object 'b'`: `union`
- `project.translate.opencl-work-item-unsupported: OpenCLWorkItemUnsupportedError: OpenCL C get_work_dim() returns the number of dimensions the host passes to clEnqueueNDRangeKernel, which no CrossGL target exposes to a kernel [project.translate.opencl-work-item-unsupported]`: `get_work_dim`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vload4' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vloadn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vload_half4' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vload_halfn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vloada_half4' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vloada_halfn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstore4' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstoren`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstore_half4' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstore_halfn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstore_half4_rte' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstore_halfn_rte`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstore_half4_rtn' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstore_halfn_rtn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstore_half4_rtp' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstore_halfn_rtp`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstore_half4_rtz' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstore_halfn_rtz`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstorea_half4' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstorea_halfn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstorea_half4_rte' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstorea_halfn_rte`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstorea_half4_rtn' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstorea_halfn_rtn`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstorea_half4_rtp' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstorea_halfn_rtp`
- `project.translate.undeclared-function: UndeclaredFunctionError: function 'vstorea_half4_rtz' is not declared: it is neither a CrossGL built-in function nor a function, structure method, type or callable value of the program (target directx) [project.translate.undeclared-function]`: `vstorea_halfn_rtz`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'image2d_msaa_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]`: `get_image_num_samples`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'queue_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]`: `get_default_queue`

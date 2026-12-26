<!-- Written from coverage.json by tools/coverage/docs.py when the Coverage workflow publishes. Do not edit. -->

# OpenCL C

Measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z (CrossTL 3.10.0) by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). The Coverage workflow writes this page from `coverage.json` each time it publishes; [COVERAGE.md](../COVERAGE.md) defines each outcome. Score = supported / (supported + refused + wrong).

| Direction | Score | Supported | Refused | Wrong | Untested | Executed | Reference tool |
|---|---:|---:|---:|---:|---:|---|---|
| output | not measured | | | | | | |
| input | 94.8 % | 713 | 39 | 0 | 0 | compile-only | clang (Ubuntu clang version 18.1.3 (1ubuntu1)) |

OpenCL C output is not measured: the OpenCL C generator has no output probes yet.

## Feature lists

- [LLVM 18.1.3 OpenCL C built-in function declarations](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c.h), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C as_type operators and printf](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/lib/Headers/opencl-c-base.h), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C pipe, enqueue and address-space built-ins](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/Builtins.def), pinned at `c13b7485b879`
- [LLVM 18.1.3 OpenCL C keyword operators](https://github.com/llvm/llvm-project/blob/c13b7485b87909fcf739f62cfa382b55407433c0/clang/include/clang/Basic/TokenKinds.def), pinned at `c13b7485b879`

## By category

Each cell counts the supported features of a category over its supported, refused and wrong ones.

| Category | input |
|---|---:|
| compute | 30/31 |
| control-flow | 57/57 |
| function | 478/515 |
| operator | 44/44 |
| resource | 47/47 |
| stage | 1/1 |
| type | 56/57 |

## Translation pairs

The cells of the translation matrix that translate OpenCL C straight to another language or another language straight to it, measured on commit [`2bd6041`](https://github.com/CrossGL/crosstl/commit/2bd604137d0b73f2913444393955b44836447632) at 2026-12-26T08:43:10Z. Each cell measures the features of the source's input row that the target has too, and its page lists the gaps.

| Source | Target | Score | Supported | Refused | Wrong | Untested | Executed |
|---|---|---:|---:|---:|---:|---:|---|
| OpenCL C | CUDA | [100.0 %](../pairs/opencl-to-cuda.md) | 256 | 0 | 0 | 0 | compile-only |
| OpenCL C | GLSL ES | [100.0 %](../pairs/opencl-to-gles.md) | 251 | 0 | 0 | 2 | compile-only |
| OpenCL C | GLSL | [100.0 %](../pairs/opencl-to-glsl.md) | 257 | 0 | 0 | 0 | yes |
| OpenCL C | HIP | [100.0 %](../pairs/opencl-to-hip.md) | 258 | 0 | 0 | 0 | compile-only |
| OpenCL C | Metal | [100.0 %](../pairs/opencl-to-metal.md) | 283 | 0 | 0 | 0 | compile-only |
| OpenCL C | Mojo | [100.0 %](../pairs/opencl-to-mojo.md) | 231 | 0 | 0 | 0 | compile-only |
| OpenCL C | Rust | [96.5 %](../pairs/opencl-to-rust.md) | 245 | 1 | 8 | 1 | yes |
| OpenCL C | Slang | [99.6 %](../pairs/opencl-to-slang.md) | 267 | 1 | 0 | 0 | yes |
| OpenCL C | SPIR-V | [100.0 %](../pairs/opencl-to-spirv.md) | 263 | 0 | 0 | 0 | yes |
| OpenCL C | WGSL | [100.0 %](../pairs/opencl-to-wgsl.md) | 241 | 0 | 0 | 0 | yes |

## Gaps

A diagnostic drops its line numbers and writes the probe's own variables as `<probe>`, and one that several features share writes each feature's name as `<feature>`.

### Input

Refused, by diagnostic:

- `project.translate.undeclared-type: UndeclaredTypeError: type 'reserve_id_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (13): `commit_read_pipe`, `commit_write_pipe`, `is_valid_reserve_id`, `reserve_read_pipe`, `reserve_write_pipe`, `sub_group_commit_read_pipe`, `sub_group_commit_write_pipe`, `sub_group_reserve_read_pipe`, `sub_group_reserve_write_pipe`, `work_group_commit_read_pipe`, `work_group_commit_write_pipe`, `work_group_reserve_read_pipe`, `work_group_reserve_write_pipe`
- `project.translate.opencl-block-unsupported: OpenCLBlockUnsupportedError: OpenCL block literals have no CrossGL equivalent: CrossGL has no closures or function values [project.translate.opencl-block-unsupported]` (5): `enqueue_kernel`, `get_kernel_max_sub_group_size_for_ndrange`, `get_kernel_preferred_work_group_size_multiple`, `get_kernel_sub_group_count_for_ndrange`, `get_kernel_work_group_size`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event, <feature>` (4): `is_valid_event`, `release_event`, `retain_event`, `set_user_event_status`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'pipe_i32' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (4): `get_pipe_max_packets`, `get_pipe_num_packets`, `read_pipe`, `write_pipe`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'ndrange_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]` (3): `ndrange_1D`, `ndrange_2D`, `ndrange_3D`
- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: <feature>: the channel format of an image is host state that no shading language reads [project.translate.opencl-image-read-unsupported]` (2): `get_image_channel_data_type`, `get_image_channel_order`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event`: `create_user_event`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: capture_event_profiling_info, create_user_event`: `capture_event_profiling_info`
- `opencl.target.unsupported: OpenCLTargetUnsupportedError: opencl.target.unsupported: cannot lower OpenCL source to directx because target lowering would produce invalid artifacts: OpenCL device-side enqueue event builtins have no target equivalent: create_user_event`: `enqueue_marker`
- `project.translate.directx-device-variable-unsupported: DeviceVariableUnsupportedError: device variable 'acc' is one object shared by every invocation, and directx output has no program-scope device memory to hold it; bind it as a buffer instead (target directx) [project.translate.directx-device-variable-unsupported]`: `device-global`
- `project.translate.directx-lowering-unsupported: DirectXLoweringRefused: DirectX cannot lower N construct: resource '<probe>' is volatile: HLSL has no volatile resource qualifier (DXC rejects 'volatile' on a global), and globallycoherent does not keep the compiler from merging or removing repeated accesses (target directx) [project.translate.directx-lowering-unsupported]`: `volatile-buffer`
- `project.translate.opencl-printf-value-unsupported: OpenCLPrintfValueUnsupportedError: OpenCL C printf returns an int (N, or -N on failure), and CrossGL printf, the Vulkan debug print, returns nothing, so its result cannot be read [project.translate.opencl-printf-value-unsupported]`: `printf`
- `project.translate.opencl-work-item-unsupported: OpenCLWorkItemUnsupportedError: OpenCL C get_work_dim() returns the number of dimensions the host passes to clEnqueueNDRangeKernel, which no CrossGL target exposes to a kernel [project.translate.opencl-work-item-unsupported]`: `get_work_dim`
- `project.translate.undeclared-type: UndeclaredTypeError: type 'queue_t' is not declared: it is neither a CrossGL built-in type nor a structure, enumeration, type alias or generic parameter of the program (target directx) [project.translate.undeclared-type]`: `get_default_queue`

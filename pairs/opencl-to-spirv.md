# CrossTL translation matrix: OpenCL C to SPIR-V

Measured on commit [`a2e3165`](https://github.com/CrossGL/crosstl/commit/a2e31652b89ac67cb2a64a2e500eaad003e16a4a) at 2026-12-06T10:12:11Z by the [Coverage workflow](https://github.com/CrossGL/crosstl/actions/workflows/coverage.yml). CrossTL translated each native OpenCL C probe whose feature SPIR-V has too straight to SPIR-V, and spirv-val checked the result. It is compile-only. [COVERAGE.md](../COVERAGE.md#translation-matrix) describes the matrix and has every other cell.

Score 96.1 %: 247 supported, 10 refused, 0 wrong, 0 untested.

## Gaps

<details>
<summary>10 gaps: 10 refused, 0 wrong</summary>

Refused, by diagnostic:

- `project.translate.opencl-image-read-unsupported: OpenCLImageReadUnsupportedError: read_imagef on tex: image1d_buffer_t has no CrossGL read (a depth image read returns one float, and a buffer image is not a texture) [project.translate.opencl-image-read-unsupported]`: `texel-buffer`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: function call 'absorb' requires a storage buffer argument for parameter q (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `aggregate-inout-parameter`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: function call 'bump' requires a storage buffer argument for parameter a (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `inout-parameter`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: function call 'outer' requires a storage buffer argument for parameter r (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `out-parameter-forwarding`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N construct: function call 'split' requires a storage buffer argument for parameter a (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `out-parameter`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: function call 'advance' requires a storage buffer argument for parameter k; function call 'advance' requires a storage buffer argument for parameter k; function call 'advance' requires a storage buffer argument for parameter k (target vulkan) [project.translate.vulk`: `loop-condition-call`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: function call 'bump' requires a storage buffer argument for parameter k; function call 'leap' requires a storage buffer argument for parameter k; function call 'leap' requires a storage buffer argument for parameter k (target vulkan) [project.translate.vulkan-loweri`: `conditional-side-effect`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: function call 'grow' requires a storage buffer argument for parameter a; function call 'grow' requires a storage buffer argument for parameter a; function call 'copy2' requires a storage buffer argument for parameter a (target vulkan) [project.translate.vulkan-lower`: `inout-argument-lvalues`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: function call 'limit' requires a storage buffer argument for parameter x; function call 'limit' requires a storage buffer argument for parameter x (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `void-return`
- `project.translate.vulkan-lowering-unsupported: SpirvLoweringRefused: SPIR-V cannot lower N constructs: function call 'slot' requires a storage buffer argument for parameter k; function call 'slot' requires a storage buffer argument for parameter k (target vulkan) [project.translate.vulkan-lowering-unsupported]`: `indexed-compound-assignment`

</details>

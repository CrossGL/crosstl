`translate-project` translates Metal kernels that read
`[[threads_per_threadgroup]]` with no configured or source workgroup size.
The kernel reads the size the host dispatches with: HLSL reads the
`CROSSGL_WORKGROUP_SIZE_{X,Y,Z}` macros, GLSL reads `local_size_*_id`
specialization constants or the same macros, and SPIR-V declares three
specialization constants. Several such kernels can share one HLSL file or
SPIR-V module, and an OpenGL split-entry artifact that no
`entry_workgroup_size_rules` pattern names keeps the host-chosen size.

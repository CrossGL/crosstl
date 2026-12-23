Rust input writes the functions of rust-gpu's `spirv_std::arch` as CrossGL built-ins:
subgroup reductions, scans, clusters, ballots, shuffles and broadcasts, atomics,
`memory_barrier` and `control_barrier`, shader clocks, geometry streams, ray tracing
and mesh calls, and `vector_extract_dynamic` (#5418, #5441). An atomic that orders other
memory accesses, and a barrier no single CrossGL barrier expresses, are refused with the
reason instead of being weakened.

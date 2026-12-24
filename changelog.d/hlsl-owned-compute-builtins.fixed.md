HLSL compute and work-graph node output preserves source-owned locals,
parameters, loop bindings and globals that share a compute built-in name such
as `threads_per_grid`, including nested declarations that shadow an outer
built-in read. It used to rewrite them to the synthesized built-in expression
and emit an unnecessary `CrossGLDispatchInfo` buffer (#2019).

SPIR-V output decorates `gl_RayTmaxEXT` in intersection shaders, and the subgroup
built-ins in every ray tracing stage but any-hit, as `Volatile`. Vulkan requires
it, and `spirv-val` refused the modules without it.

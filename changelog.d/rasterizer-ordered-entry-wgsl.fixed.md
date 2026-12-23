SPIR-V output orders a rasterizer-ordered fragment entry parameter (MSL's `[[raster_order_group(N)]]`) with
SPV_EXT_fragment_shader_interlock, as it already did a rasterizer-ordered global; before, the entry parameter
was declared as a plain storage buffer or image and its accesses ran unordered. WGSL output refuses a
rasterizer-ordered resource with a diagnostic naming it, since WGSL has no rasterizer-ordered views or
fragment shader interlock; before, the ordering was silently dropped.

WGSL preserves infinities and NaNs from constant divisions when the shader declares
its own `INFINITY`, `NAN`, bit-cast functions or names used by the runtime helper.

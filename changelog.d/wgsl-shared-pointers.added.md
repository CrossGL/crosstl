WGSL input accepts functions that take a pointer to storage or workgroup memory, including atomics and runtime-sized
arrays. Each call works on the memory itself, where a copy was passed before. `quantizeToF16` reaches every target.
